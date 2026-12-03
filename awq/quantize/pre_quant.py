import gc
from collections import defaultdict
from operator import attrgetter

import torch
from torch import nn
from tqdm import tqdm
from transformers.models.bloom.modeling_bloom import BloomForCausalLM
from transformers.models.opt.modeling_opt import OPTForCausalLM
from transformers.models.llama.modeling_llama import LlamaForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

from awq.utils.module import append_str_prefix, get_op_name, set_op_by_name
from .auto_clip import apply_clip, auto_clip_block
from .auto_scale import apply_scale, auto_scale_block


def get_named_linears(module):
    return dict((path, child) for path, child in module.named_modules() if isinstance(child, nn.Linear))


def _layout(model):
    name = type(model).__name__
    family = str(type(model)).lower()
    if name in ("LlamaForCausalLM", "Qwen2ForCausalLM"):
        return "model.layers", ("model.embed_tokens", "model.rotary_emb")
    if name == "InternVL3":
        base = "language_model.model."
        return base + "layers", (base + "embed_tokens", base + "rotary_emb", "vision_model.embeddings")
    if name == "LlavaLlamaForCausalLM":
        return "model.layers", ("model.embed_tokens", "model.vision_tower.vision_tower.vision_model.embeddings")
    if isinstance(model, OPTForCausalLM):
        return "model.decoder.layers", ("model.decoder.embed_tokens", "model.decoder.embed_positions")
    if isinstance(model, BloomForCausalLM):
        return "transformer.h", ("transformer.word_embeddings", "transformer.word_embeddings_layernorm")
    if "mpt" in family:
        return "transformer.blocks", ("transformer.wte", "transformer.emb_drop")
    if "falcon" in family:
        return "transformer.h", ("transformer.word_embeddings",)
    if "bigcode" in family:
        return "transformer.h", ("transformer.wte", "transformer.wpe", "transformer.drop")
    if "neox" in family:
        return "gpt_neox.layers", ("gpt_neox.embed_in", "gpt_neox.emb_dropout", "embed_out")
    if name == "LlavaLlamaModel":
        return "llm.model.layers", ("llm.model.embed_tokens",)
    raise NotImplementedError(type(model))


def get_blocks(model):
    path, _ = _layout(model)
    return attrgetter(path)(model)


def move_embed(model, device):
    if isinstance(model, (LlamaForCausalLM, Qwen2ForCausalLM)):
        embeddings = ("model.embed_tokens", "model.rotary_emb")
    else:
        _, embeddings = _layout(model)
    for path in embeddings:
        child = attrgetter(path)(model)
        set_op_by_name(model, path, child.to(device))


def _collect_first_input(model, blocks, ids):
    captured = []
    kwargs = {}
    class Capture(nn.Module):
        def __init__(self, first):
            super().__init__()
            self.first = first

        def forward(self, hidden, **options):
            kwargs.update(options)
            captured.append(hidden)
            raise ValueError

    first = blocks[0].cuda()
    move_embed(model, "cuda")
    blocks[0] = Capture(first)
    try:
        family = type(model).__name__
        entry = model.llm if family == "LlavaLlamaModel" else model
        if family == "InternVL3":
            entry = model.language_model
        entry(ids.to(next(model.parameters()).device))
    except ValueError:
        pass
    finally:
        blocks[0] = first.cpu()
        move_embed(model, "cpu")
    return captured[0], kwargs


def _forward_and_record(block, hidden, options):
    inputs = defaultdict(list)
    def recorder(path):
        def record(layer, args, output):
            inputs[path].append(args[0].detach().cpu())
        return record
    handles = [layer.register_forward_hook(recorder(path)) for path, layer in get_named_linears(block).items()]
    try:
        result = block(hidden.to(next(block.parameters()).device), **options)[0]
    finally:
        for handle in handles:
            handle.remove()
    return result, {name: torch.cat(batches) for name, batches in inputs.items()}


@torch.no_grad()
def run_awq(model, enc, w_bit, q_config, n_samples=512, seqlen=512, auto_scale=True,
            mse_range=True, calib_data="pileval"):
    from awq.utils.calib_data import get_calib_dataset

    if "bigcode" in str(type(model)).lower():
        model.transformer.bias = model.transformer.bias.to("cuda")
    blocks = get_blocks(model)
    ids = torch.cat(get_calib_dataset(data=calib_data, tokenizer=enc, n_samples=n_samples, block_size=seqlen))
    hidden, options = _collect_first_input(model, blocks, ids)
    del ids
    gc.collect()
    torch.cuda.empty_cache()
    calibration = {"scale": [], "clip": []}
    for block in tqdm(blocks, desc="Running AWQ..."):
        block.cuda()
        hidden, features = _forward_and_record(block, hidden, options)
        torch.cuda.empty_cache()
        if auto_scale:
            scales = auto_scale_block(block, options, w_bit, q_config, features)
            apply_scale(block, scales, features)
            calibration["scale"].extend(append_str_prefix(scales, get_op_name(model, block) + "."))
        torch.cuda.empty_cache()
        if mse_range:
            limits = auto_clip_block(block, w_bit, q_config, features)
            apply_clip(block, limits)
            calibration["clip"].extend(append_str_prefix(limits, get_op_name(model, block) + "."))
        block.cpu()
        del features
        gc.collect()
        torch.cuda.empty_cache()
    return calibration


def apply_awq(model, awq_results):
    for name, apply in (("scale", apply_scale), ("clip", apply_clip)):
        apply(model, awq_results[name])
