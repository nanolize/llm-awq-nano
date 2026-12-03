# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import math
import os
from pathlib import Path
from dataclasses import asdict
import torch
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
from huggingface_hub import repo_exists, file_exists
from huggingface_hub.utils import HFValidationError
from llava.constants import MEDIA_TOKENS
from llava.utils.logging import logger
from llava.utils.tokenizer import infer_stop_tokens
from llava.model.utils import packing


def has_tokenizer(repo_id_or_path):
    name = "tokenizer_config.json"
    if (Path(repo_id_or_path) / name).exists():
        return True
    try:
        return repo_exists(repo_id_or_path) and file_exists(repo_id_or_path, name)
    except HFValidationError:
        return False


def context_length_extension(config):
    orig = getattr(config, "max_position_embeddings", None)
    length = getattr(config, "model_max_length", None)
    if orig and length > orig:
        print(f"Scaling RoPE from {orig} to {length}")
        config.rope_scaling = dict(type="linear", factor=float(math.ceil(length / orig)))
    return config


def _config(path, backend, length):
    cfg = AutoConfig.from_pretrained(path)
    cfg._attn_implementation, cfg.model_max_length = backend, length
    return context_length_extension(cfg) if length is not None else cfg


def _tokenizer(path, cfg, length):
    if not has_tokenizer(path):
        path = os.path.join(path, "llm")
    if not has_tokenizer(path):
        raise ValueError(f"Cannot find tokenizer in {path}.")
    tok = AutoTokenizer.from_pretrained(path, legacy=False, padding_side="right", use_fast=False)
    if length is not None:
        tok.model_max_length = length
    template = getattr(cfg, "chat_template", None)
    if template is not None:
        logger.info(f"Using chat template: {template}")
        file = Path(__file__).parent / "chat_templates" / f"{template}.jinja"
        tok.chat_template = file.read_text().replace("    ", "").replace("\n", "")
    tok.stop_tokens = infer_stop_tokens(tok)
    tok.stop_token_ids = tok.convert_tokens_to_ids(tok.stop_tokens)
    tok.media_tokens, tok.media_token_ids = MEDIA_TOKENS, {}
    for name, token in MEDIA_TOKENS.items():
        tok.add_tokens([token], special_tokens=True)
        tok.media_token_ids[name] = tok.convert_tokens_to_ids(token)
    return tok


def build_tokenizer(model_name_or_path, config, attn_implementation=None, model_max_length=None, *args, **kwargs):
    _config(model_name_or_path, attn_implementation, model_max_length)
    return _tokenizer(model_name_or_path, config, model_max_length)


def build_llm_and_tokenizer(model_name_or_path, config, attn_implementation=None, model_max_length=None, *args, **kwargs):
    cfg = _config(model_name_or_path, attn_implementation, model_max_length)
    path = model_name_or_path
    kind = kwargs.pop("quantize_model_class", None)
    if kind is not None:
        options = kwargs.pop("model_args", None)
        assert options is not None
        fields = asdict(options)
        if kind == "QLlamaForCausalLM":
            from .qllama import QLlamaConfig as Config
        elif kind == "QMemLlamaForCausalLM":
            from .qmemllama import QMemLlamaConfig as Config
        elif kind == "FP8LinearQwen2ForCausalLM":
            from .fp8linearqwen2 import FP8LinearQwen2Config as Config
            from .configuration_quantize import QuantizationConfig
        elif kind in ("FP8ActivationQwen2ForCausalLM", "FP8ActivationResidualQwen2ForCausalLM"):
            from ..coat.activation.models._fp8_quantization_config import QuantizationConfig
            if kind == "FP8ActivationQwen2ForCausalLM":
                from .fp8activationqwen2 import FP8ActivationQwen2Config as Config
            else:
                from .fp8activationresidualqwen2 import FP8ActivationResidualQwen2Config as Config
            path = kwargs.pop("fp8_llm_cfg", None)
        else:
            raise ValueError(f"{kind} is not supported quantize_model_class.")
        cfg.architectures = kind
        if kind.startswith("FP8"):
            cfg.coat_fp8_args = asdict(QuantizationConfig(**fields))
            fields = {k:v for k,v in fields.items() if k not in cfg.coat_fp8_args}
        backend = cfg._attn_implementation
        cfg = Config(**cfg.to_dict())
        if kind != "QMemLlamaForCausalLM":
            cfg._attn_implementation = backend
        cfg.update(fields)
    dtype = getattr(torch, config.model_dtype.split(".")[-1])
    model = AutoModelForCausalLM.from_pretrained(path, *args, config=cfg, torch_dtype=dtype, **kwargs)
    packing.patch(model)
    tok = _tokenizer(model_name_or_path, config, model_max_length)
    config.hidden_size = model.config.hidden_size
    return model, tok
