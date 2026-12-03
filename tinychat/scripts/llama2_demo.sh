checkpoint=/data/llm/checkpoints/llama2-hf/llama-2-7b-chat
prefix=llama-2-7b-chat-w4-g128
packed="quant_cache/${prefix}-awq"
mkdir -p quant_cache
python -m awq.entry --model_path "$checkpoint" --w_bit 4 --q_group_size 128 \
  --load_awq "awq_cache/$prefix.pt" --q_backend real --dump_quant "$packed.pt"
chat() {
    python demo.py --model_type llama --model_path "$checkpoint" --q_group_size 128 --precision W4A16 "$@"
}
chat --load_quant "$packed.pt"
python split_ckpt.py --input_path "$packed.pt" --output_path "$packed"
chat --load_quant "$packed" --mem_efficient_load --flash_attn --chunk_prefilling
