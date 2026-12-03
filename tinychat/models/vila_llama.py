import warnings
from transformers import AutoConfig, PreTrainedModel
from llava.model.llava_arch import LlavaMetaForCausalLM, LlavaMetaModel
from llava.model.utils import get_model_config
from llava.model.multimodal_encoder.builder import build_vision_tower
from llava.model.multimodal_projector.builder import build_mm_projector
from .llama import LlamaForCausalLM


class VilaLlamaForCausalLM(LlavaMetaModel, LlavaMetaForCausalLM, PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.init_vlm(config)

    def init_vlm(self, config=None, *args, **kwargs):
        if any(hasattr(self, key) for key in ("llm", "vision_tower", "mm_projector")):
            return
        if not hasattr(config, "model_dtype"):
            warnings.warn("model_dtype not found in config, defaulting to torch.float16.")
            config.model_dtype = "torch.float16"
        paths = get_model_config(config)
        if len(paths) != 3:
            raise ValueError("`llm_cfg` `mm_projector_cfg` `vision_tower_cfg` not found in the config.")
        self.llm = LlamaForCausalLM(AutoConfig.from_pretrained(paths[0]))
        self.vision_tower, self.mm_projector = build_vision_tower(paths[1], config), build_mm_projector(paths[2], config)
        self.post_config()
        self.is_loaded = True
        assert any(m is not None for m in (self.llm, self.mm_projector, self.vision_tower)), "At least one of the components must be instantiated."

    def forward(self, input_ids=None, start_pos=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, labels=None, use_cache=None, output_attentions=None, output_hidden_states=None,
                images=None, return_dict=None, special_token=False, chunk_prefilling=False):
        self.freezed_module_patch()
        if inputs_embeds is None:
            inputs_embeds = self.prepare_inputs_labels_for_multimodal(input_ids, position_ids, attention_mask,
                                                                     past_key_values, labels, images)[4]
        return self.llm(None if inputs_embeds is not None else input_ids, start_pos, inputs_embeds, chunk_prefilling)
