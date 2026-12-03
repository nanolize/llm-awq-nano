import gc

import torch
from torch import nn

from awq.utils.module import get_op_by_name
from .quantizer import pseudo_quantize_tensor


@torch.no_grad()
def auto_clip_layer(w, input_feat, n_bit, q_config, n_grid=20, max_shrink=0.5, n_sample_token=512):
    assert w.ndim == 2
    width = q_config["q_group_size"]
    if width <= 0:
        width = w.size(1)
    tokens = input_feat.view(-1, input_feat.size(-1))
    tokens = tokens.reshape(len(tokens), -1, width)[::len(tokens) // n_sample_token].to(w.device)
    batch = 64 if w.size(0) % 256 else 256
    assert w.size(0) % batch == 0
    best_ranges = []
    for weights in w.reshape(w.size(0), 1, -1, width).split(batch):
        original = (weights * tokens).sum(-1)
        peak = weights.abs().amax(-1, keepdim=True)
        chosen = peak.clone()
        errors = torch.ones_like(peak) * 1e9
        for index in range(int(n_grid * max_shrink)):
            cap = peak * (1 - index / n_grid)
            quantized = pseudo_quantize_tensor(weights.clamp(-cap, cap), n_bit, **q_config)
            error = ((quantized * tokens).sum(-1) - original).square().mean(1).reshape_as(errors)
            improves = error < errors
            chosen = torch.where(improves, cap, chosen)
            errors = torch.where(improves, error, errors)
        best_ranges.append(chosen[:, 0])
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cat(best_ranges)


@torch.no_grad()
def auto_clip_block(module, w_bit, q_config, input_feat):
    limits = []
    for path, projection in module.named_modules():
        if not isinstance(projection, nn.Linear) or any(s in path for s in ("q_", "k_", "query", "key", "Wqkv")):
            continue
        limits.append((path, auto_clip_layer(projection.cuda().weight, input_feat[path], w_bit, q_config)))
        projection.cpu()
    return limits


@torch.no_grad()
def apply_clip(module, clip_list):
    for path, bound in clip_list:
        projection = get_op_by_name(module, path).cuda()
        weight = projection.weight
        limit = bound.to(weight)
        groups = weight.data.reshape(*limit.shape[:2], -1)
        weight.data = groups.clamp(-limit, limit).reshape_as(weight)
        projection.cpu()
