from collections import defaultdict

import torch
from torch import nn
from tqdm import tqdm

try:
    import llava
    from llava.media import Image, Video
    from llava.mm_utils import process_image, process_images
    from llava.constants import DEFAULT_IMAGE_TOKEN
    from llava.utils.media import extract_media
except ImportError:
    print("VILA is not installed. Multimodal features will not be available. To activate, please install VILA at https://github.com/NVlabs/VILA.")


def _observe(model, data, static):
    model.eval()
    stats = defaultdict(dict) if static else {}
    def hook(name):
        def record(layer, inputs, outputs):
            values = inputs[0] if isinstance(inputs, tuple) else inputs
            if static:
                output = outputs[0] if isinstance(outputs, tuple) else outputs
                for key, tensor in (("input", values), ("output", output)):
                    peak = tensor.detach().abs().amax().item()
                    stats[name][key] = max(stats[name].get(key, peak), peak)
            else:
                peak = values.detach().view(-1, values.size(-1)).abs().amax(0).float().cpu()
                stats[name] = torch.maximum(stats[name], peak) if name in stats else peak
        return record
    handles = [m.register_forward_hook(hook(n)) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    indices = tqdm(range(data.size(1 if static else 0)))
    try:
        for index in indices:
            model(data[index:index + 1])
            if static:
                import numpy as np
                mean = np.mean([item["input"] for item in stats.values()])
                indices.set_description(f"Mean input scale: {mean:.2f}")
    finally:
        for handle in handles:
            handle.remove()
    return stats


@torch.no_grad()
def get_act_scales(model, data):
    return _observe(model, data, False)


@torch.no_grad()
def get_static_decoder_layer_scales(model, data):
    next(model.parameters())
    stats = _observe(model, data, True)
    scales = []
    for i in range(model.config.num_hidden_layers):
        layer = f"vision_tower.vision_model.encoder.layers.{i}."
        def at(projection, field):
            return stats[layer + projection][field] / 127
        row = {f"{p}_output_scale": at(f"self_attn.{p}_proj", "output") for p in "qkv"}
        row["attn_input_scale"] = at("self_attn.q_proj", "input")
        row["out_input_scale"] = at("self_attn.out_proj", "input")
        for p in ("fc1", "fc2"):
            row[p + "_input_scale"] = at("mlp." + p, "input")
        scales.append(row)
    return scales, stats


def get_smooth_scale(model_path, media):
    network = llava.load(model_path, devices=[0])
    del network.llm, network.mm_projector
    torch.cuda.empty_cache()
    network = network.cuda().eval()
    prompt = []
    for path in media or ():
        if path.endswith((".jpg", ".jpeg", ".png")):
            prompt.append(Image(path))
        elif path.endswith((".mp4", ".mkv", ".webm")):
            prompt.append(Video(path))
        else:
            raise ValueError(f"Unsupported media type: {path}")
    messages = [{"from": "human", "value": prompt}]
    config = network.config
    inputs = extract_media(messages, config)
    for kind, items in inputs.items():
        if kind == "image":
            processor = network.vision_tower.image_processor
            if len(items) == 1 and config.image_aspect_ratio == "dynamic":
                config.image_processor = processor
                images = process_image(items[0], config, None, enable_dynamic_res=True).half()
                messages[0]["value"] = messages[0]["value"].replace(
                    DEFAULT_IMAGE_TOKEN, (DEFAULT_IMAGE_TOKEN + "\n") * len(images))
            else:
                images = process_images(items, processor, config).half()
            inputs[kind] = list(images)
        elif kind == "video":
            inputs[kind] = [process_images(clip, network.vision_tower.image_processor, config).half()
                            for clip in items]
        else:
            raise ValueError(f"Unsupported media type: {kind}")
    samples = torch.cat(inputs["video"], dim=1)
    network.vision_tower.eval()
    return get_act_scales(network.vision_tower, samples)


@torch.no_grad()
def smooth_ln_fcs(ln, fcs, act_scales, alpha=0.5):
    projections = fcs if isinstance(fcs, list) else [fcs]
    assert isinstance(ln, nn.LayerNorm)
    for layer in projections:
        assert isinstance(layer, nn.Linear) and layer.in_features == ln.weight.numel() == act_scales.numel()
    peaks = torch.stack([p.weight.abs().amax(0) for p in projections]).amax(0).clamp_min(1e-5)
    factor = (act_scales.to(projections[0].weight).pow(alpha) / peaks.pow(1-alpha)).clamp_min(1e-5)
    for parameter in (ln.weight, ln.bias):
        parameter.div_(factor)
    for layer in projections:
        layer.weight.mul_(factor)


@torch.no_grad()
def smooth_lm(model, scales, alpha=0.5):
    if "siglip" in str(type(model)).lower():
        for path, block in model.named_modules():
            if "siglipencoderlayer" in str(type(block)).lower():
                qkv = [getattr(block.self_attn, p + "_proj") for p in "qkv"]
                smooth_ln_fcs(block.layer_norm1, qkv, scales[path + ".self_attn.q_proj"], alpha)
                smooth_ln_fcs(block.layer_norm2, block.mlp.fc1, scales[path + ".mlp.fc1"], alpha)
