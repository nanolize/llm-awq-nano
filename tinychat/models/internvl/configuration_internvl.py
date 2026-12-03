# Copyright (c) 2024 OpenGVLab
# SPDX-License-Identifier: MIT

from copy import deepcopy
from transformers import PretrainedConfig, LlamaConfig, Qwen2Config
from transformers.utils import logging

logger = logging.get_logger(__name__)


class InternVisionConfig(PretrainedConfig):
    model_type = "intern_vit_6b"

    def __init__(self, num_channels=3, patch_size=14, image_size=224, qkv_bias=False, hidden_size=3200,
                 num_attention_heads=25, intermediate_size=12800, qk_normalization=True, num_hidden_layers=48,
                 use_flash_attn=True, hidden_act="gelu", norm_type="rms_norm", layer_norm_eps=1e-6,
                 dropout=0., drop_path_rate=0., attention_dropout=0., initializer_range=.02,
                 initializer_factor=.1, **kwargs):
        fields = {k:v for k,v in locals().items() if k not in ("self", "__class__", "kwargs")}
        super().__init__(**kwargs)
        self.__dict__.update(fields)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        data, options = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)
        data = data.get("vision_config", data)
        kind = data.get("model_type", cls.model_type)
        if kind != cls.model_type:
            logger.warning(f"You are using a model of type {kind} to instantiate a model of type {cls.model_type}. This is not supported for all configurations of models and can yield errors.")
        return cls.from_dict(data, **options)


class InternVLChatConfig(PretrainedConfig):
    is_composition, model_type = True, "internvl_chat"

    def __init__(self, vision_config=None, llm_config=None, use_backbone_lora=0, use_llm_lora=0,
                 select_layer=-1, force_image_size=None, downsample_ratio=.5, template=None,
                 dynamic_image_size=False, use_thumbnail=False, ps_version="v1", min_dynamic_patch=1,
                 max_dynamic_patch=6, **kwargs):
        options = {k:v for k,v in locals().items() if k not in ("self", "__class__", "kwargs", "vision_config", "llm_config")}
        super().__init__(**kwargs)
        if vision_config is None:
            logger.info("vision_config is None. Initializing the InternVisionConfig with default values.")
            vision_config = dict(architectures=["InternVisionModel"])
        if llm_config is None:
            logger.info("llm_config is None. Initializing the LlamaConfig config with default values (`LlamaConfig`).")
            llm_config = dict(architectures=["Qwen2ForCausalLM"])
        kind = llm_config["architectures"][0]
        config_cls = {"Qwen2ForCausalLM": Qwen2Config, "LlamaForCausalLM": LlamaConfig}.get(kind)
        if config_cls is None:
            raise ValueError(f"Unsupported architecture: {kind}")
        self.vision_config, self.llm_config = InternVisionConfig(**vision_config), config_cls(**llm_config)
        self.__dict__.update(options)
        self.tie_word_embeddings = self.llm_config.tie_word_embeddings
        for key in ("select_layer", "ps_version", "min_dynamic_patch", "max_dynamic_patch"):
            logger.info(f"{'vision_' if key == 'select_layer' else ''}{key}: {options[key]}")

    def to_dict(self):
        state = deepcopy(vars(self))
        state.update(model_type=self.model_type, llm_config=self.llm_config.to_dict(), vision_config=self.vision_config.to_dict())
        return state
