# Copyright 2023 Haotian Liu
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
import torch
from torch import nn
from transformers import CLIPVisionModel
from tinychat.utils import constants as C
from .llama import Transformer, LlamaForCausalLM
from .llava_base.vision import build_vision_projector, build_vision_tower
from .vision_inputs import pad_sequences, splice_features


class LlavaLlamaModel(Transformer):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        if hasattr(config, "mm_vision_tower"):
            self.vision_tower = build_vision_tower(config, delay_load=True)
            self.mm_projector = build_vision_projector(config)

    def get_vision_tower(self):
        tower = getattr(self, "vision_tower", None)
        return tower[0] if isinstance(tower, list) else tower

    def initialize_vision_modules(self, model_args, fsdp=None):
        cfg = self.config
        cfg.mm_vision_tower = model_args.vision_tower
        tower = self.get_vision_tower()
        if tower is None:
            tower = build_vision_tower(model_args)
            self.vision_tower = [tower] if fsdp else tower
        else:
            tower.load_model()
        cfg.mm_vision_select_layer, cfg.mm_vision_select_feature = model_args.mm_vision_select_layer, model_args.mm_vision_select_feature
        cfg.use_mm_proj, cfg.mm_hidden_size = True, tower.hidden_size
        cfg.mm_projector_type = getattr(model_args, "mm_projector_type", "linear")
        if getattr(self, "mm_projector", None) is None:
            self.mm_projector = build_vision_projector(cfg)
        else:
            self.mm_projector.requires_grad_(True)
        path = model_args.pretrain_mm_mlp_adapter
        if path is not None:
            weights = torch.load(path, map_location="cpu")
            self.mm_projector.load_state_dict({k.split("mm_projector.")[1]:v for k,v in weights.items() if "mm_projector" in k})


class LlavaLlamaForCausalLM(LlamaForCausalLM):
    def __init__(self, config, dev="cuda"):
        nn.Module.__init__(self)
        self.config, self.device = config, dev
        self.pretraining_tp, self.vocab_size = config.pretraining_tp, config.vocab_size
        self.model = LlavaLlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, False)

    def get_model(self):
        return self.model

    def get_vision_tower(self):
        return self.model.get_vision_tower()

    def encode_images(self, images):
        tower = self.get_vision_tower().half()
        return self.model.mm_projector(tower(images))

    def prepare_inputs_labels_for_multimodal(self, input_ids, position_ids, attention_mask, past_key_values, labels, images):
        tower = self.get_vision_tower()
        if tower is None or images is None or input_ids.size(1) == 1:
            if tower is not None and images is not None and past_key_values is not None:
                width = past_key_values[-1][-1].size(-2)+1
                attention_mask = nn.functional.pad(attention_mask, (0, width-attention_mask.size(1)), value=1)
                position_ids = attention_mask.sum(1, keepdim=True)-1
            return input_ids, position_ids, attention_mask, past_key_values, None, labels
        if isinstance(images, list) or images.ndim == 5:
            out = self.encode_images(torch.cat(list(images)))
            frames = [group.flatten(0, 1).to(self.device) for group in out.split([len(im) for im in images])]
        else:
            frames = self.encode_images(images).to(self.device)
        if getattr(self.config, "tune_mm_mlp_adapter", False) and getattr(self.config, "mm_use_im_start_end", False):
            raise NotImplementedError
        rows, targets, idx = [], [], 0
        mask = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        limit = getattr(self.config, "tokenizer_model_max_length", None)
        for i, keep in enumerate(mask):
            ids = input_ids[i, keep]
            label = ids.new_full(ids.shape, C.LLAVA_IGNORE_INDEX) if labels is None else labels[i, keep]
            image_tokens = ids == C.LLAVA_DEFAULT_IMAGE_TOKEN_IDX
            positions = image_tokens.nonzero().flatten().tolist()
            if positions:
                embeds = self.model.embed_tokens(ids.masked_fill(image_tokens, 0))
                embeds, label = splice_features(embeds, label, positions, frames[idx:idx+len(positions)], C.LLAVA_IGNORE_INDEX)
            else:
                embeds = torch.cat((self.model.embed_tokens(ids), frames[idx][:0]))
            idx += max(1, len(positions))
            rows.append(embeds[:limit])
            targets.append(label[:limit])
        left = getattr(self.config, "tokenizer_padding_side", "right") == "left"
        x, y, mask = pad_sequences(rows, targets, left)
        if position_ids is not None:
            position_ids = (mask.long().cumsum(-1)-1).masked_fill(~mask, 0).to(position_ids)
        return (None, position_ids, mask.to(attention_mask) if attention_mask is not None else None,
                past_key_values, x, y if labels is not None else None)

    def default_inputs_embeds_for_multimodal(self, input_ids, inputs_embeds, images):
        x = self.model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        tower = self.get_vision_tower().vision_tower
        if tower is None or images is None or input_ids.size(1) == 1 and not self.training:
            return x
        cfg = self.config
        with nullcontext() if getattr(cfg, "tune_vision_encoder", False) else torch.no_grad():
            if isinstance(images, list):
                images = torch.cat([t[None] if t.ndim == 3 else t for t in images])
            pixels = images.to(next(tower.parameters()).dtype)
            if "visiontransformer" in type(tower).__name__.lower():
                encoded = tower(pixels)
            else:
                states = tower(pixels, output_hidden_states=True).hidden_states
                layer = getattr(cfg, "mm_vision_select_layer", -1)
                if abs(layer) > 100:
                    a, b = divmod(abs(layer), 100)
                    encoded = torch.cat((states[b], states[-a]), -1)
                else:
                    encoded = states[layer]
            if isinstance(tower, CLIPVisionModel):
                encoded = encoded[:, 1:].to(images.dtype)
        projected = self.model.mm_projector(encoded)
        alpha = getattr(cfg, "neftune_alpha", 0)
        if alpha > 0:
            bound = alpha / (projected.size(-2)*projected.size(-1))**.5
            projected = projected + torch.empty_like(projected).uniform_(-bound, bound)
        shape = (1024, 1664) if cfg.mm_projector_type == "dsresampler" else (256, cfg.mm_hidden_size*(1+(cfg.mm_projector_type=="linear2")))
        dummy = self.model.mm_projector(x.new_zeros((1, *shape)))[0]
        result, frame = [], 0
        for row, ids in zip(x, input_ids):
            locations = (ids == C.LLAVA_DEFAULT_IMAGE_PATCH_TOKEN_IDX).nonzero().flatten()
            if locations.numel() == 0:
                result.append(row + (dummy*0.).sum())
                continue
            while locations.numel():
                if frame >= len(projected):
                    if self.training:
                        print("%"*20, "INDEXING ERROR!")
                        break
                    raise ValueError("INDEXING ERROR!")
                feature = projected[frame]
                size = len(feature)
                begin = locations[0].item()
                row = torch.cat((row[:begin], feature, row[begin+size:]))
                assert locations.numel() >= size, (locations.numel()-size, size)
                locations = locations[size:]
                frame += 1
            if self.training and locations.numel():
                print("%"*20, "ERROR! masked_indices not empty...")
            result.append(row)
        return torch.stack(result)

    def initialize_vision_tokenizer(self, model_args, tokenizer):
        if model_args.mm_use_im_patch_token:
            tokenizer.add_tokens([C.LLAVA_DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))
        if model_args.mm_use_im_start_end:
            n = tokenizer.add_tokens([C.LLAVA_DEFAULT_IM_START_TOKEN, C.LLAVA_DEFAULT_IM_END_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))
            inp, out = self.get_input_embeddings(), self.get_output_embeddings()
            if n:
                for weight in (inp.weight.data, out.weight.data):
                    weight[-n:] = weight[:-n].mean(0, keepdim=True)
            if model_args.tune_mm_mlp_adapter:
                inp.requires_grad_(True)
                out.requires_grad_(False)
            if model_args.pretrain_mm_mlp_adapter:
                state = torch.load(model_args.pretrain_mm_mlp_adapter, map_location="cpu")["model.embed_tokens.weight"]
                assert n == 2
                if state.shape != inp.weight.shape and len(state) != n:
                    raise ValueError(f"Unexpected embed_tokens_weight shape. Pretrained: {state.shape}. Current: {inp.weight.shape}. Numer of new tokens: {n}.")
                inp.weight.data[-n:] = state[-n:]
        elif model_args.mm_use_im_patch_token and model_args.tune_mm_mlp_adapter:
            self.get_input_embeddings().requires_grad_(False)
            self.get_output_embeddings().requires_grad_(False)

    def forward(self, input_ids=None, start_pos=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, labels=None, use_cache=None, output_attentions=None, output_hidden_states=None,
                images=None, return_dict=None, special_token=False, chunk_prefilling=False):
        if inputs_embeds is None:
            if special_token:
                input_ids, _, _, _, inputs_embeds, _ = self.prepare_inputs_labels_for_multimodal(
                    input_ids, position_ids, attention_mask, past_key_values, labels, images)
            else:
                inputs_embeds = self.default_inputs_embeds_for_multimodal(input_ids, None, images)
                input_ids = None
        return super().forward(input_ids, start_pos or 0, inputs_embeds, chunk_prefilling)

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs):
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]
        args = dict(inputs_embeds=inputs_embeds) if past_key_values is None and inputs_embeds is not None else dict(input_ids=input_ids)
        args.update(past_key_values=past_key_values, **kwargs)
        return args
