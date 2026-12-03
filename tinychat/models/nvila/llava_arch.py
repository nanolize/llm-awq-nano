# Copyright 2023 Haotian Liu
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import logging
import math
import os
import time
import warnings
from collections import defaultdict, deque, OrderedDict
import torch
from torch.nn import functional as F
from hydra.utils import instantiate
from transformers import AutoConfig, GenerationConfig
from transformers.modeling_utils import no_init_weights
from llava.constants import DEFAULT_IMAGE_TOKEN, IGNORE_INDEX
from llava.mm_utils import process_image, process_images
from llava.model.configuration_llava import LlavaConfig as ExternalConfig
from llava.model.language_model.builder import build_llm_and_tokenizer
from llava.model.multimodal_encoder.builder import build_vision_tower
from llava.model.multimodal_projector.builder import build_mm_projector
from llava.model.utils import get_model_config
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation
from .builder import build_tokenizer
from .configuration_llava import LlavaConfig
from ..vision_inputs import splice_features, pad_sequences


def components(config):
    if not hasattr(config, "model_dtype"):
        warnings.warn("model_dtype not found in config, defaulting to torch.float16.")
        config.model_dtype = "torch.float16"
    paths = get_model_config(config)
    if len(paths) != 3:
        raise ValueError("`llm_cfg` `mm_projector_cfg` `vision_tower_cfg` not found in the config.")
    return paths


class LlavaMetaModel:
    def init_vlm(self, config, *args, **kwargs):
        if any(hasattr(self, name) for name in ("vision_tower", "llm", "mm_projector")):
            return
        self.llm_cfg, vis, proj = components(config)
        self.tokenizer = build_tokenizer(self.llm_cfg, config, *args, **kwargs)
        self.vision_tower, self.mm_projector = build_vision_tower(vis, config), build_mm_projector(proj, config)
        self.encoders = {}
        for name in ("image", "video"):
            spec = getattr(self.config, name + "_encoder")
            self.encoders[name] = instantiate(json.loads(spec) if isinstance(spec, str) else spec, parent=self)
        self.post_config()
        self.is_loaded = True
        assert self.vision_tower is not None or self.mm_projector is not None, "At least one of the components must be instantiated."

    @classmethod
    def load_from_config(cls, model_path_or_config, *args, **kwargs):
        return None

    @classmethod
    def load_pretrained(cls, model_path_or_config, *args, **kwargs):
        kwargs.pop("config", None)
        if isinstance(model_path_or_config, str):
            cfg = AutoConfig.from_pretrained(model_path_or_config)
        elif isinstance(model_path_or_config, (LlavaConfig, ExternalConfig)):
            cfg = model_path_or_config
        else:
            raise NotImplementedError(f"wrong type, {type(model_path_or_config)}                                       False")
        llm, vis, proj = components(cfg)
        with no_init_weights(_enable=True):
            model = cls(cfg, *args, **kwargs)
        if not getattr(model, "is_loaded", False):
            model.llm, model.tokenizer = build_llm_and_tokenizer(llm, cfg, *args, **kwargs)
            model.vision_tower, model.mm_projector = build_vision_tower(vis, cfg), build_mm_projector(proj, cfg)
            model.post_config()
            model.is_loaded = True
            assert any(m is not None for m in (model.llm, model.vision_tower, model.mm_projector)), "At least one of the components must be instantiated."
        return model

    def save_pretrained(self, output_dir, state_dict=None):
        state = self.state_dict() if state_dict is None else state_dict
        if getattr(self, "tokenizer", None):
            self.tokenizer.save_pretrained(os.path.join(output_dir, "llm"))
        for name in ("llm", "vision_tower", "mm_projector"):
            component = self._component(name)
            if component is None:
                continue
            folder = os.path.join(output_dir, name)
            print(f"saving {name} to {folder}")
            component.config._name_or_path = folder
            prefix = "vision_tower.vision_tower." if name == "vision_tower" else name+"."
            weights = OrderedDict((k.split(prefix)[-1], v) for k,v in state.items() if name in k)
            dest = component.vision_tower if name == "vision_tower" else component
            dest.save_pretrained(folder, state_dict=weights)
            setattr(self.config, name+"_cfg", component.config)
            if name == "vision_tower":
                component.image_processor.save_pretrained(folder)
                if hasattr(component.config, "auto_map") and "radio" not in type(component).__name__.lower():
                    del component.config.auto_map
        self.config.architectures, self.config._name_or_path = [type(self).__name__], output_dir
        self.config.save_pretrained(output_dir)

    def _component(self, name):
        component = getattr(self, name, None)
        return component[0] if isinstance(component, list) else component

    def get_llm(self):
        return self._component("llm")

    def get_lm_head(self):
        return getattr(self.get_llm(), "lm_head", None)

    def get_vision_tower(self):
        return self._component("vision_tower")

    def get_mm_projector(self):
        return self._component("mm_projector")

    def post_config(self):
        for name in ("vision_tower", "mm_projector"):
            if getattr(self.config, name+"_cfg", None) is None:
                setattr(self.config, name+"_cfg", self._component(name).config)

    @staticmethod
    def merge_chessboard(x, num_split_h, num_split_w):
        h, w = num_split_h, num_split_w
        assert len(x) % (h*w) == 0
        if x.ndim == 3:
            side = math.isqrt(x.size(1))
            x = x.transpose(1, 2).unflatten(2, (side, side))
        tiles = x.unflatten(0, (h, w, -1)).permute(2, 3, 0, 4, 1, 5)
        return tiles.reshape(-1, x.size(1), h*x.size(2), w*x.size(3))

    @staticmethod
    def split_chessboard(x, num_split_h, num_split_w):
        h, w = num_split_h, num_split_w
        assert x.size(2)%h == 0 and x.size(3)%w == 0
        tiles = x.reshape(*x.shape[:2], h, x.size(2)//h, w, x.size(3)//w)
        return tiles.permute(2, 4, 0, 1, 3, 5).flatten(0, 2)

    def merge_features_for_dynamic_s2(self, image_features, block_sizes):
        tower = self.get_vision_tower()
        scales, target = tower.scales, tower.resize_output_to_scale_idx
        images, shapes, pos = [], [], 0
        for grid in block_sizes:
            if grid is None:
                tile = self.merge_chessboard(image_features[pos:pos+1], 1, 1)
                images.append(tile.repeat(1, len(scales), 1, 1))
                shapes.append((1, 1))
                pos += 1
            else:
                sizes = [(scale//scales[0],)*2 for scale in scales[:-1]] + [grid]
                maps = []
                for h, w in sizes:
                    maps.append(self.merge_chessboard(image_features[pos:pos+h*w], h, w))
                    pos += h*w
                shape = maps[target].shape[-2:]
                channels = [F.interpolate(m.float(), size=shape, mode="area").to(m.dtype) for m in maps]
                images.append(torch.cat(channels, 1))
                shapes.append(sizes[target])
        assert pos == len(image_features)
        return images, shapes

    def encode_images(self, images, block_sizes=None):
        tokens = self.get_vision_tower()(images)
        project = self.get_mm_projector()
        if not getattr(self.config, "dynamic_s2", False):
            return project(tokens)
        fields, shapes = self.merge_features_for_dynamic_s2(tokens, block_sizes if block_sizes is not None else [None]*len(images))
        parts = [self.split_chessboard(x, *shape).flatten(2).transpose(1, 2) for x, shape in zip(fields, shapes)]
        outputs = project(torch.cat(parts)).split([len(x) for x in parts])
        return torch.stack([self.merge_chessboard(v, *grid)[0].flatten(1).T for v, grid in zip(outputs, shapes)])

    def _temporary_reorder_cache(self, past_key_values, sorted_idx):
        return self.get_llm()._temporary_reorder_cache(past_key_values, sorted_idx)

    def get_input_embeddings(self):
        return self.get_llm().get_input_embeddings()

    def get_output_embeddings(self):
        return self.get_llm().get_output_embeddings()

    def resize_token_embeddings(self, embed_size):
        self.get_llm().resize_token_embeddings(embed_size)


class LlavaMetaForCausalLM:
    def _embed(self, input_ids, media, media_config, labels, attention_mask):
        x = self.llm.model.embed_tokens(input_ids)
        queues = {name: deque(self.encoders[name](objects, media_config[name])) for name, objects in (media or {}).items()}
        for dummy in queues.pop("dummy", ()):
            x = x + dummy.sum()*0
        mapping = {token: name for name, token in self.tokenizer.media_token_ids.items()}
        mask = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        labels = torch.full_like(input_ids, IGNORE_INDEX) if labels is None else labels
        rows, targets = [], []
        for i, keep in enumerate(mask):
            text = x[i, keep]
            ids = input_ids[i, :len(text)]
            selected = torch.zeros_like(ids, dtype=torch.bool)
            for token in mapping:
                selected |= ids == token
            positions = selected.nonzero().flatten().tolist()
            kinds = [mapping[t] for t in ids[selected].tolist()]
            features = [queues[name].popleft() for name in kinds]
            row, label = splice_features(text, labels[i, keep], positions, features, IGNORE_INDEX)
            rows.append(row)
            targets.append(label)
        for name, queue in queues.items():
            if queue:
                raise ValueError(f"Not all {name} embeddings are consumed!")
        limit = self.tokenizer.model_max_length
        if any(len(row) > limit for row in rows):
            warnings.warn(f"Truncating sequences to `model_max_length` ({limit}).")
            rows, targets = [row[:limit] for row in rows], [row[:limit] for row in targets]
        return pad_sequences(rows, targets, self.tokenizer.padding_side != "right", IGNORE_INDEX)

    @torch.inference_mode()
    def generate(self, input_ids=None, media=None, media_config=None, attention_mask=None, quant_llm=True, **generation_kwargs):
        x, _, mask = self._embed(input_ids, media, media_config, None, attention_mask)
        return self.llm.generate(inputs_embeds=x, attention_mask=mask, quant_llm=quant_llm, **generation_kwargs)

    @property
    def default_generation_config(self):
        cfg = copy.deepcopy(self.generation_config or GenerationConfig())
        tok = self.tokenizer
        if tok.eos_token_id is None:
            raise ValueError("Tokenizer must have an EOS token")
        if cfg.max_length == GenerationConfig().max_length:
            cfg.max_length = tok.model_max_length
        for name in ("pad_token_id", "bos_token_id"):
            if getattr(cfg, name) is None:
                setattr(cfg, name, getattr(tok, name) or tok.eos_token_id)
        if cfg.eos_token_id is None:
            cfg.eos_token_id = tok.stop_token_ids
        return cfg

    def _prepare_media(self, conversation, benchmark):
        cfg = self.config
        media, options = extract_media(conversation, cfg), defaultdict(dict)
        processor = self.vision_tower.image_processor
        for name, items in media.items():
            if name == "video":
                media[name] = [process_images(frames, processor, cfg).half() for frames in items]
                continue
            if name != "image":
                raise ValueError(f"Unsupported media type: {name}")
            if len(items) == 1 and cfg.image_aspect_ratio in ("dynamic", "dynamic_s2"):
                cfg.image_processor = processor
                if cfg.image_aspect_ratio == "dynamic":
                    pixels = process_image(items[0], cfg, None, enable_dynamic_res=True).half()
                    if benchmark and pixels.ndim == 3:
                        pixels = pixels[None]
                    first = conversation[0]
                    first["value"] = first["value"].replace(DEFAULT_IMAGE_TOKEN, (DEFAULT_IMAGE_TOKEN+"\n")*len(pixels))
                else:
                    if isinstance(cfg.s2_scales, str):
                        cfg.s2_scales = [int(s) for s in cfg.s2_scales.split(",")]
                    pixels, grid = process_image(items[0], cfg, None, enable_dynamic_s2=True)
                    pixels = pixels.half()
                    if benchmark and pixels.ndim == 3:
                        pixels = pixels[None]
                    options[name]["block_sizes"] = [grid]
            else:
                pixels = process_images(items, processor, cfg).half()
            media[name] = list(pixels)
        return media, options

    @torch.inference_mode()
    def prepare_media(self, conversation):
        return self._prepare_media(conversation, False)

    def _prompt(self, prompt, benchmark=False):
        conversation = [{"from":"human", "value":prompt}]
        media, options = self._prepare_media(conversation, benchmark)
        ids = tokenize_conversation(conversation, self.tokenizer, add_generation_prompt=True)
        return ids.cuda()[None], media, options

    @torch.inference_mode()
    def generate_content(self, prompt, generation_config=None, quant_llm=True):
        ids, media, options = self._prompt(prompt)
        cfg = generation_config or self.default_generation_config
        args = dict(input_ids=ids, media=media, media_config=options, generation_config=cfg)
        try:
            tokens = self.generate(**args, quant_llm=quant_llm)
        except ValueError:
            if not cfg.do_sample:
                raise
            logging.warning("Generation failed with sampling, retrying with greedy decoding.")
            cfg.do_sample = False
            tokens = self.generate(**args)
        return self.tokenizer.decode(tokens[0], skip_special_tokens=True).strip()

    @torch.inference_mode()
    def benchmark(self, prompt, quant_llm):
        ids, media, options = self._prompt(prompt, True)
        for _ in range(10):
            torch.cuda.synchronize()
            start = time.time()
            x, _, mask = self._embed(ids, media, options, None, None)
            torch.cuda.synchronize()
            elapsed = time.time()-start
            torch.cuda.empty_cache()
        frames = list(media.get("image", ()))
        for video in media.get("video", ()):
            frames.extend(video)
        shape = " x ".join(map(str, frames[-1].shape)) if frames else ""
        print(f"Time of vision tower and others is {elapsed:.5f} s for {len(frames)} images ({shape})")
        self.llm.benchmark(inputs_embeds=x, attention_mask=mask, quant_llm=quant_llm)

    @torch.inference_mode()
    def stream_gen(self, input_ids, media, media_cfg, start_pos, chunk_prefilling, quant_llm, attention_mask=None):
        if media is None:
            x = self.llm.model.embed_tokens(input_ids)
        else:
            if self.config.image_aspect_ratio == "dynamic":
                where = (input_ids == 151649).nonzero()
                if len(where) == 1:
                    i = where[0, 1].item()
                    span = input_ids.new_tensor([198, 151649, 198]).repeat(len(media["image"]))
                    input_ids = torch.cat((input_ids[0, :i], span, input_ids[0, i+1:]))[None].to("cuda", torch.int)
            x = self._embed(input_ids, media, media_cfg, None, None)[0]
        if quant_llm:
            logits = self.llm(None, start_pos, x, chunk_prefilling)
        elif hasattr(self.llm, "forwardfp16"):
            logits = self.llm.forwardfp16(None, start_pos, x, chunk_prefilling)
        else:
            logits = self.llm(None, start_pos, x, chunk_prefilling, quant=False)
        return logits, x.size(1)
