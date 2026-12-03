# Copyright 2023 Haotian Liu
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from transformers import AutoConfig, PreTrainedModel
from .nvila.configuration_llava import LlavaConfig
from .nvila.llava_arch import LlavaMetaModel, LlavaMetaForCausalLM
from .qwen2 import Qwen2ForCausalLM, disable_init

disable_init()


class LlavaLlamaConfig(LlavaConfig):
    model_type = "llava_llama"


class NVILAQwen2(LlavaMetaModel, LlavaMetaForCausalLM, PreTrainedModel):
    config_class = LlavaLlamaConfig
    supports_gradient_checkpointing = _supports_flash_attn_2 = True
    main_input_name = "input_embeds"

    def __init__(self, config=None, llm=True, *args, **kwargs):
        super().__init__(config)
        self.init_vlm(config, *args, **kwargs)
        self.llm_cfg = AutoConfig.from_pretrained(self.llm_cfg, init_weights=False)
        self.llm = Qwen2ForCausalLM.from_pretrained(self.llm_cfg._name_or_path).cpu() if llm else None
        if llm:
            self.llm.resize_token_embeddings(len(self.tokenizer))

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, config=None, cache_dir=None,
                        ignore_mismatched_sizes=False, force_download=False, local_files_only=False, token=None,
                        revision="main", use_safetensors=None, **kwargs):
        return cls.load_pretrained(pretrained_model_name_or_path, *model_args, config=config, cache_dir=cache_dir,
                                   ignore_mismatched_sizes=ignore_mismatched_sizes, force_download=force_download,
                                   local_files_only=local_files_only, token=token, revision=revision,
                                   use_safetensors=use_safetensors, **kwargs)

    def forward(self, input_ids=None, media=None, images=None, media_config=None, attention_mask=None,
                position_ids=None, past_key_values=None, inputs_embeds=None, labels=None, packing=True,
                seqlens_in_batch=None, dpo_forward=False, **kwargs):
        freeze = getattr(self, "freezed_module_patch", None)
        if freeze is not None:
            freeze()
        if images is not None:
            if media is not None:
                raise ValueError("Both 'media' and 'images' are provided. Please provide only one.")
            media = dict(image=images)
        if inputs_embeds is None:
            inputs_embeds, labels, attention_mask = self._embed(input_ids, media, defaultdict(dict) if media_config is None else media_config,
                                                               labels, attention_mask)
        out = self.llm(inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
                       past_key_values=past_key_values, labels=labels, **kwargs)
        return (out.logits, labels) if dpo_forward else out
