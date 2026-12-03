model=PATH_TO_INTERNVL
name=InternVL3-8B
scale="awq_cache/${name}-w4-g128.pt"
checkpoint="quant_cache/${name}-w4-128-awq"
awq() {
    python -m awq.entry --model_path "$model" --w_bit 4 --q_group_size 128 "$@"
}
awq --run_awq --dump_awq "$scale"
awq --load_awq "$scale" --q_backend real --dump_quant "$checkpoint.pt"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python internvl_demo.py --model-path "$model" \
  --quant_path "${checkpoint}-v2.pt" --media ../figures/vila-logo.jpg --max_seq_len 4096 \
  --chunk_prefilling --model_type internvl3 --quant_VT --quant_llm
