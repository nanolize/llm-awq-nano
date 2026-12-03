import time
import warnings
import torch
from torch import nn
from transformers import AutoTokenizer, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.utils import logging
from llava.media import Image, Video
from .internvl.configuration_internvl import InternVLChatConfig
from .internvl.internvit import InternVisionModel, has_flash_attn
from .internvl.media import load_image, load_video
from .internvl.conversation import get_conv_template
from .qwen2 import Qwen2ForCausalLM, disable_init
from .llama import LlamaForCausalLM

logger = logging.get_logger(__name__)
disable_init()


class InternVL3(PreTrainedModel):
    config_class = InternVLChatConfig
    base_model_prefix, main_input_name = "language_model", "pixel_values"
    supports_gradient_checkpointing = _supports_flash_attn_2 = True
    _no_split_modules = ["InternVisionModel", "LlamaDecoderLayer", "Qwen2DecoderLayer"]

    def __init__(self, config, vision_model=None, language_model=None, use_flash_attn=True):
        super().__init__(config)
        self.tokenizer = AutoTokenizer.from_pretrained(config.name_or_path, use_fast=False, trust_remote_code=True)
        vis, llm = config.vision_config, config.llm_config
        self.patch_size, self.downsample_ratio = vis.patch_size, config.downsample_ratio
        self.select_layer, self.ps_version, self.template = config.select_layer, config.ps_version, config.template
        grid = (config.force_image_size or vis.image_size)//self.patch_size
        self.num_image_token = int(grid**2 * self.downsample_ratio**2)
        vis.use_flash_attn = bool(has_flash_attn and use_flash_attn)
        llm._attn_implementation = "flash_attention_2" if vis.use_flash_attn else "eager"
        logger.info(f"num_image_token: {self.num_image_token}")
        logger.info(f"ps_version: {self.ps_version}")
        self.vision_model = InternVisionModel(vis) if vision_model is None else vision_model
        if language_model is None:
            arch = llm.architectures[0]
            factory = {"LlamaForCausalLM": LlamaForCausalLM, "Qwen2ForCausalLM": Qwen2ForCausalLM}.get(arch)
            if factory is None:
                raise NotImplementedError(f"{arch} is not implemented.")
            language_model = factory(llm)
        self.language_model = language_model
        h = vis.hidden_size * int(1/self.downsample_ratio)**2
        self.mlp1 = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, llm.hidden_size), nn.GELU(),
                                  nn.Linear(llm.hidden_size, llm.hidden_size))
        self.conv_template = get_conv_template(self.template)
        self.img_context_token_id, self.system_message = None, self.conv_template.system_message

    def freezed_module_patch(self):
        for component in (self.mlp1, self.vision_model, self.language_model):
            component.eval()

    def pixel_shuffle(self, x, scale_factor=.5):
        batch, width, height, channels = x.shape
        w, h = int(width*scale_factor), int(height*scale_factor)
        grid = x.reshape(batch, width, h, -1).transpose(1, 2).reshape(batch, h, w, -1)
        if self.ps_version == "v1":
            warnings.warn("In ps_version 'v1', the height and width have not been swapped back, which results in a transposed image.")
            return grid
        return grid.transpose(1, 2).contiguous()

    @torch.inference_mode()
    def prepare_media(self, conversation):
        media, counts = dict(image=[], video=[]), None
        for item in conversation[0]["value"]:
            if isinstance(item, Image):
                media["image"].append(load_image(item.path))
            elif isinstance(item, Video):
                frames, counts = load_video(item.path)
                media["video"].extend(frames)
        return media, counts if media["video"] else None

    @torch.inference_mode()
    def extract_features(self, pixel_values):
        all_states = self.select_layer != -1
        out = self.vision_model(pixel_values=pixel_values, return_dict=True, output_hidden_states=all_states)
        x = (out.hidden_states[self.select_layer] if all_states else out.last_hidden_state)[:, 1:]
        side = int(x.size(1)**.5)
        grid = self.pixel_shuffle(x.unflatten(1, (side, side)), self.downsample_ratio)
        return self.mlp1(grid.flatten(1, 2))

    def extract_feature(self, pixel_values):
        return self.extract_features(pixel_values)

    @torch.inference_mode()
    def _embed(self, input_ids, media, media_config, labels, attention_mask):
        mask = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask
        x = self.language_model.get_input_embeddings()(input_ids)
        frames = media["image"] or media["video"]
        if frames:
            features = self.extract_features(torch.cat(frames).half().cuda()).reshape(-1, x.size(-1))
            selected = input_ids == self.img_context_token_id
            x[selected] = x[selected]*0. + features
        return x, None, mask

    @torch.inference_mode()
    def stream_gen(self, input_ids, media, media_cfg, start_pos, chunk_prefilling, quant_llm, attention_mask=None):
        if media is None:
            x = self.language_model.get_input_embeddings()(input_ids).clone()
        else:
            x = self._embed(input_ids, media, None, None, attention_mask)[0]
        if quant_llm:
            logits = self.language_model(None, start_pos, x, chunk_prefilling)
        elif hasattr(self.language_model, "forwardfp16"):
            logits = self.language_model.forwardfp16(None, start_pos, x, chunk_prefilling)
        else:
            logits = self.language_model(None, start_pos, x, chunk_prefilling, quant=False)
        return logits, x.size(1)

    @torch.inference_mode()
    def benchmark(self, prompt, quant_llm):
        media, video_counts = self.prepare_media([dict(value=prompt)])
        question = "".join(item for item in prompt if isinstance(item, str))
        counts = [len(i) for i in media["image"]] or video_counts or []
        if "<image>" not in question:
            prefix = "<image>\n" if media["image"] else "".join(f"Frame{i+1}: <image>\n" for i in range(len(counts)))
            question = prefix + question
        template = get_conv_template(self.template)
        template.set_system_message(self.system_message)
        self.tokenizer.convert_tokens_to_ids(template.sep.strip())
        for role, msg in zip(template.roles, (question, None)):
            template.append_message(role, msg)
        query = template.get_prompt()
        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        for patches in counts:
            span = "<img>" + "<IMG_CONTEXT>"*(patches*self.num_image_token) + "</img>"
            query = query.replace("<image>", span, 1)
        batch = self.tokenizer(query, return_tensors="pt")
        ids, mask = (batch[key].to(self.device) for key in ("input_ids", "attention_mask"))
        for _ in range(10):
            torch.cuda.synchronize()
            start = time.time()
            x, _, mask = self._embed(ids, media, None, None, mask)
            torch.cuda.synchronize()
            elapsed = time.time()-start
            torch.cuda.empty_cache()
        if counts:
            frames = media["image"] or media["video"]
            kind = "images" if media["image"] else "video frames"
            size = " x ".join(str(dim) for dim in frames[0].shape[1:])
            print(f"Time of vision tower and others is {elapsed:.5f} s for {sum(counts)} {kind} ({size})")
        tokens = self.language_model.benchmark(inputs_embeds=x, attention_mask=mask, quant_llm=quant_llm)
        return self.tokenizer.decode(tokens[0], skip_special_tokens=True).strip()

    @torch.inference_mode()
    def forward(self, pixel_values, input_ids=None, attention_mask=None, position_ids=None, image_flags=None,
                past_key_values=None, labels=None, use_cache=None, output_attentions=None, output_hidden_states=None,
                return_dict=None):
        structured = self.config.use_return_dict if return_dict is None else return_dict
        x = self.language_model.get_input_embeddings()(input_ids).clone()
        features = self.extract_feature(pixel_values)[image_flags.squeeze(-1) == 1].reshape(-1, x.size(-1))
        if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
            print(f"dynamic ViT batch size: {len(pixel_values)}, images per sample: {len(pixel_values)/len(x)}, dynamic token length: {x.size(1)}")
        selected = input_ids == self.img_context_token_id
        try:
            x[selected] = x[selected] * 0. + features
        except RuntimeError as error:
            print(f"warning: {error}, input_embeds[selected].shape={x[selected].shape}, vit_embeds.shape={features.shape}")
            idx = selected.nonzero()[:len(features)]
            x[idx[:, 0], idx[:, 1]] = features[:len(idx)]
        out = self.language_model(inputs_embeds=x, attention_mask=attention_mask, position_ids=position_ids,
                                  past_key_values=past_key_values, use_cache=use_cache, output_attentions=output_attentions,
                                  output_hidden_states=output_hidden_states, return_dict=structured)
        logits = out.logits if structured else out[0]
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits[..., :-1, :].reshape(-1, logits.size(-1)),
                                               labels[..., 1:].reshape(-1).to(logits.device))
        if not structured:
            return (loss, *out) if loss is not None else out
        return CausalLMOutputWithPast(loss=loss, logits=logits, hidden_states=out.hidden_states,
                                     past_key_values=out.past_key_values, attentions=out.attentions)
