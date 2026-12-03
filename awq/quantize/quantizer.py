import gc
from operator import attrgetter

import torch
from tqdm import tqdm
from transformers.models.bloom.modeling_bloom import BloomBlock

from awq.utils.module import set_op_by_name
from .qmodule import ScaledActivation, WQLinear

EMBEDDING_KEYWORDS = ["embed"]
LM_HEAD_KEYWORDS = ["lm_head", "embed_out", "output"]


def scale_activations(module):
    template = next(module.parameters())
    family = str(type(module)).lower()
    if isinstance(module, BloomBlock):
        name, source = "mlp.gelu_impl", "mlp.dense_h_to_4h"
    elif "mptblock" in type(module).__name__.lower():
        name, source = "ffn.act", "ffn.up_proj"
    elif "falcon" in family or "neox" in family:
        name, source = "mlp.act", "mlp.dense_h_to_4h"
    elif "bigcode" in family:
        name, source = "mlp.act", "mlp.c_proj"
    else:
        return
    activation = attrgetter(name)(module)
    if not isinstance(activation, ScaledActivation):
        width = attrgetter(source)(module).out_features
        set_op_by_name(module, name, ScaledActivation(activation, template.new_ones(width)))


def pseudo_quantize_tensor(w, n_bit=8, zero_point=True, q_group_size=-1, inplace=False,
                           get_scale_zp=False):
    rows = w
    if q_group_size > 0:
        assert w.size(-1) % q_group_size == 0
        rows = w.reshape(-1, q_group_size)
    assert rows.ndim == 2
    if zero_point:
        min_val = rows.amin(1, keepdim=True)
    # Legacy symmetric quantization reads an unset minimum.
    lower = min_val
    limit = 2**n_bit - 1
    step = (rows.amax(1, keepdim=True) - lower).clamp_min(1e-5) / limit
    zp = (lower / step).round().neg().clamp(0, limit)
    assert not step.isnan().any() and not rows.isnan().any()
    quant = rows.div_(step) if inplace else rows / step
    quant.round_().add_(zp).clamp_(0, limit).sub_(zp).mul_(step)
    assert not quant.isnan().any()
    value = quant.reshape_as(w)
    if get_scale_zp:
        return value, step.reshape(w.shape[0], -1), zp.reshape(w.shape[0], -1)
    return value


def _layers(model, description):
    from .pre_quant import get_blocks, get_named_linears
    for block in tqdm(get_blocks(model), desc=description):
        yield block, get_named_linears(block)


def release_memory():
    torch.cuda.empty_cache()
    gc.collect()


@torch.no_grad()
def pseudo_quantize_model_weight(model, w_bit, q_config):
    for _, projections in _layers(model, "pseudo weight quantization..."):
        for dense in projections.values():
            weight = dense.cuda().weight
            weight.data = pseudo_quantize_tensor(weight.data, w_bit, **q_config)
            dense.cpu()


@torch.no_grad()
def real_quantize_model_weight(model, w_bit, q_config, init_only=False):
    assert q_config["zero_point"], "We only support zero_point quantization now."
    label = "real weight quantization..." + ("(init only)" if init_only else "")
    for block, projections in _layers(model, label):
        scale_activations(block)
        for path, dense in projections.items():
            factors = ()
            if not init_only:
                weight = dense.cuda().weight
                values, step, zero = pseudo_quantize_tensor(weight.data, w_bit, get_scale_zp=True, **q_config)
                weight.data = values
                factors = (step, zero)
            packed = WQLinear.from_linear(dense, w_bit, q_config["q_group_size"], init_only, *factors)
            if not init_only:
                dense.cpu()
            packed.to(next(block.parameters()).device)
            set_op_by_name(block, path, packed)
            if not init_only:
                release_memory()
    release_memory()
