# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

from transformers import PretrainedConfig


class LlavaConfig(PretrainedConfig):
    model_type = "llava"

    def __init__(self, llm_cfg=None, vision_tower_cfg=None, mm_projector_cfg=None, architectures=None,
                 resume_path=None, hidden_size=None, mm_hidden_size=None, image_aspect_ratio=None, num_video_frames=None,
                 fps=None, mm_vision_select_layer=None, mm_vision_select_feature=None, mm_use_im_start_end=False,
                 mm_use_im_patch_token=False, mm_projector_lr=None, vision_tower_lr=None, vision_resolution=None,
                 interpolate_mode=None, s2=None, dynamic_s2=None, s2_scales=None, s2_max_split_size=None,
                 s2_resize_output_to_scale_idx=0, min_tiles=1, max_tiles=12, num_time_tokens=None, time_token_format=None,
                 image_encoder='{"_target_": "llava.model.encoders.BasicImageEncoder"}',
                 video_encoder='{"_target_": "llava.model.encoders.BasicVideoEncoder"}', **kwargs):
        fields = {k:v for k,v in locals().items() if k not in ("self", "__class__", "kwargs")}
        super().__init__()
        vars(self).update(fields)
