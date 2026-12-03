import json
import os

import accelerate
import torch
from datasets import load_dataset
from lm_eval import evaluator
from lm_eval.base import BaseLM
from tqdm import tqdm


class EvalModel(BaseLM):
    def __init__(self, model_name, model, tokenizer, batch_size=1, max_length=-1):
        super().__init__()
        assert isinstance(batch_size, int)
        self.model_name, self.model, self.tokenizer = model_name, model, tokenizer
        model.eval()
        self.vocab_size = tokenizer.vocab_size
        self._batch_size, self._max_length = batch_size, max_length

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        if self._max_length == -1:
            config = self.model.config
            for field in ("n_ctx", "max_position_embeddings", "n_positions"):
                if hasattr(config, field):
                    return getattr(config, field)
            if any(name in self.model_name for name in ("bloom", "llama", "mpt", "falcon")):
                return 2048
            print(config)
            raise NotImplementedError
        return self._max_length

    @property
    def max_gen_toks(self):
        return 256

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def device(self):
        return "cuda"

    def tok_encode(self, string):
        return self.tokenizer.encode(string, add_special_tokens=False)

    def tok_decode(self, tokens):
        return self.tokenizer.decode(tokens)

    @torch.no_grad()
    def _model_call(self, inps):
        from transformers.models.t5.modeling_t5 import T5ForConditionalGeneration

        options = {}
        if isinstance(self.model, T5ForConditionalGeneration):
            start = inps.new_full((len(inps), 1), self.model.generation_config.decoder_start_token_id)
            options["decoder_input_ids"] = torch.cat((start, inps), 1)
        scores = self.model(inps, **options)[0]
        return scores[..., :50257] if "opt" in self.model_name else scores

    def _model_generate(self, context, max_length, eos_token_id):
        return self.model.generate(context, do_sample=False, eos_token_id=eos_token_id, max_length=max_length)


def select_devices(options):
    size = options.model_path.rsplit("-", 1)[-1]
    billions = 1 if size.endswith("m") else float(size[:-1])
    count = 1 if billions < 20 else 4 if billions < 50 else 8
    options.parallel = count > 1
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    visible = ",".join(devices[:count])
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
    print("CUDA_VISIBLE_DEVICES: ", visible)


def place_checkpoint(model, device_map):
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    if "" in device_map:
        model = model.to(torch.device(device_map[""]))
    else:
        def by_suffix(suffix):
            return next((m for n, m in model.named_modules() if n.endswith(suffix)), None)
        modeling = accelerate.utils.modeling
        tied = modeling.find_tied_parameters(model)
        devices = set(device_map.values())
        main = "cpu" if devices in ({"cpu"}, {"cpu", "disk"}) else next(
            device for device in device_map.values() if device not in ("disk", "cpu"))
        offload = [by_suffix(n) for n, device in device_map.items() if device == "cpu"]
        hook = None
        for child in offload:
            _, hook = accelerate.cpu_offload_with_hook(child, execution_device=main, prev_module_hook=hook)
        if len(offload) > 1:
            offload[0]._hf_hook.prev_module_hook = hook
        for name, device in device_map.items():
            if device != "cpu":
                placement = AlignDevicesHook(torch.device(device), place_submodules=True, io_same_device=True)
                add_hook_to_module(by_suffix(name), placement)
        modeling.retie_parameters(model, tied)
    model.hf_device_map = device_map
    return model


def _write(path, result):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as stream:
        json.dump(result, stream, indent=2)


@torch.no_grad()
def _perplexity(model, tokenizer):
    corpus = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    ids = tokenizer("\n\n".join(corpus["text"]), return_tensors="pt").input_ids.to(model.device)
    length = model.seqlen = 2048
    n = ids.numel() // length
    model.eval()
    losses = []
    for i in tqdm(range(n), desc="evaluating..."):
        piece = ids[:, i*length:(i+1)*length].to(model.device)
        scores = model(piece).logits[:, :-1].contiguous().float()
        labels = piece[:, 1:]
        loss = torch.nn.functional.cross_entropy(scores.flatten(0, 1), labels.reshape(-1))
        losses.append(loss.float() * length)
    return (torch.stack(losses).sum() / (length * n)).exp().item()


def evaluate(options, model, tokenizer):
    if options.tasks == "wikitext":
        value = _perplexity(model, tokenizer)
        print(value)
        result = {"ppl": value}
        if options.output_path is not None:
            _write(options.output_path, result)
    else:
        adapter = EvalModel(options.model_path, model, tokenizer, options.batch_size)
        result = evaluator.simple_evaluate(
            tasks=options.tasks.split(","), model=adapter, num_fewshot=options.num_fewshot,
            batch_size=options.batch_size, no_cache=True,
        )
        print(evaluator.make_table(result))
    if options.output_path is not None:
        os.makedirs(os.path.dirname(options.output_path), exist_ok=True)
        result["config"]["model"] = options.model_path
        _write(options.output_path, result)
