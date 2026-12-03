#!/bin/sh
model_path=PATH/TO/NVILA
media=https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-VL/space_woaudio.mp4
awq() {
    python -m awq.entry --vila-20 --q_group_size 128 --w_bit 4 "$@"
}
awq --model_path "$model_path" --smooth_scale --media_path "$media" \
    --act_scale_path awq_cache/NVILA-VT-smooth-scale.pt --dump_awq awq_cache/NVILA.pt --run_awq
awq --model_path "$model_path/llm" --q_backend real --load_awq awq_cache/NVILA.pt \
    --dump_quant quant_cache/NVILA-w4-g128-awq.pt
