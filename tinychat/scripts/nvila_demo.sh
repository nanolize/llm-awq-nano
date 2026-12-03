model=PATH_TO_NVILA
name=NVILA-8B
scale="awq_cache/${name}-smooth-scale.pt"
awq="awq_cache/${name}.pt"
weights="quant_cache/${name}-w4-g128-awq.pt"
python -m awq.entry --model_path "$model" --w_bit 4 --q_group_size 128 --smooth_scale --vila-20 \
  --media_path https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-VL/space_woaudio.mp4 \
  --act_scale_path "$scale" --run_awq --dump_awq "$awq"
python -m awq.entry --model_path "$model/llm" --w_bit 4 --q_group_size 128 --load_awq "$awq" \
  --q_backend real --vila-20 --dump_quant "$weights"
python nvila_demo.py --model-path "$model" --quant_path "$weights" --media ../figures/nvila-logo.jpg \
  --act_scale_path "$scale" --all --chunk_prefilling --model_type nvila --vis-image
