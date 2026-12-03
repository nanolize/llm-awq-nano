import os
import re
import torch
from torch import nn
from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel


class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()
        self.vision_tower_name, self.is_loaded = vision_tower, False
        self.select_layer = args.mm_vision_select_layer
        self.select_feature = getattr(args, "mm_vision_select_feature", "patch")
        if delay_load:
            self.cfg_only = CLIPVisionConfig.from_pretrained(vision_tower)
        else:
            self.load_model()

    def load_model(self):
        name = self.vision_tower_name
        self.image_processor = CLIPImageProcessor.from_pretrained(name)
        self.vision_tower = CLIPVisionModel.from_pretrained(name).requires_grad_(False)
        self.is_loaded = True

    def feature_select(self, image_forward_outs):
        features = image_forward_outs.hidden_states[self.select_layer]
        if self.select_feature == "cls_patch":
            return features
        if self.select_feature != "patch":
            raise ValueError(f"Unexpected select feature: {self.select_feature}")
        return features[:, 1:]

    @torch.no_grad()
    def forward(self, images):
        def encode(batch):
            out = self.vision_tower(batch.to(device=self.device, dtype=self.dtype), output_hidden_states=True)
            return self.feature_select(out).to(batch.dtype)
        return [encode(image[None]) for image in images] if isinstance(images, list) else encode(images)

    @property
    def dummy_feature(self):
        return torch.zeros((1, self.hidden_size), dtype=self.dtype, device=self.device)

    @property
    def config(self):
        return self.vision_tower.config if self.is_loaded else self.cfg_only

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches(self):
        cfg = self.config
        return (cfg.image_size//cfg.patch_size)**2


def build_vision_tower(vision_tower_cfg, **kwargs):
    name = getattr(vision_tower_cfg, "mm_vision_tower", getattr(vision_tower_cfg, "vision_tower", None))
    if os.path.exists(name) or name.startswith(("openai", "laion")):
        return CLIPVisionTower(name, vision_tower_cfg, **kwargs)
    raise ValueError(f"Unknown vision tower: {name}")


class IdentityProjector(nn.Identity):
    @property
    def config(self):
        return dict(mm_projector_type="identity")


class ClipRange(nn.Module):
    def __init__(self, bounds):
        super().__init__()
        for name, value in zip(("min", "max"), bounds):
            self.register_buffer(name, value.detach().reshape(1, -1))

    def forward(self, x):
        return x.clamp(self.min, self.max)


def build_vision_projector(config, delay_load=False, **kwargs):
    kind = getattr(config, "mm_projector_type", "linear")
    if kind == "identity":
        return IdentityProjector()
    def linear():
        return nn.Linear(config.mm_hidden_size, config.hidden_size)
    if kind == "linear":
        return linear()
    if kind == "linearclip":
        bounds = torch.load(config.min_max_range_path)
        assert bounds is not None
        return nn.Sequential(linear(), ClipRange(bounds))
    match = re.fullmatch(r"mlp(\d+)x_gelu", kind)
    if match:
        blocks = [linear()]
        for _ in range(1, int(match[1])):
            blocks.extend((nn.GELU(), nn.Linear(config.hidden_size, config.hidden_size)))
        return nn.Sequential(*blocks)
    raise ValueError(f"Unknown projector type: {kind}")
