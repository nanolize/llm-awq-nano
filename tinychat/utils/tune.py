import time
import numpy as np
import torch
from awq.quantize.qmodule import WQLinear


def device_warmup(device: str):
    matrix = torch.randn((8192,) * 2).to(device)
    for _ in range(100):
        torch.mm(matrix, matrix)


def tune_llava_patch_embedding(vision_tower, device):
    tower = vision_tower.vision_tower
    if "intern" not in type(vision_tower).__name__.lower():
        tower = tower.vision_model
    conv = tower.embeddings.patch_embedding.to(vision_tower.device)
    pixels = torch.randn(1, conv.in_channels, 336, 336).to(conv.weight)
    for _ in range(100):
        conv(pixels)


def _time_module(module, inputs, measure_iters=1000):
    for _ in range(measure_iters):
        module(inputs)
    samples = []
    for _ in range(measure_iters):
        torch.cuda.synchronize()
        start = time.time()
        module(inputs)
        torch.cuda.synchronize()
        samples.append(time.time() - start)
    return np.median(samples)


def tune_wqlinear(module, measure_iters=1000):
    weights = module.scales
    device_warmup(str(weights.device))
    probe = torch.randn(1, module.in_features, device=weights.device, dtype=weights.dtype)
    times = []
    for split in (1, 2, 4, 8, 16, 32):
        module.split_k_iters = split
        times.append((_time_module(module, probe, measure_iters), -split))
    module.split_k_iters = -min(times)[1]
    return module.split_k_iters


def tune_all_wqlinears(model, measure_iters: int=1000):
    cache = {}
    for _, layer in model.named_modules():
        if isinstance(layer, WQLinear):
            shape = layer.in_features, layer.out_features
            if shape not in cache:
                print(f"Tuning {shape}...")
                cache[shape] = tune_wqlinear(layer)
            layer.split_k_iters = cache[shape]
