#!/bin/sh
model_path=$1
model_name=$2
recipe=$3
calibration=awq_cache/"$model_name"-w4-g128.pt
weights=quant_cache/"$model_name"-w4-g128-awq.pt
if [ "$recipe" = vila15 ]; then
    weights="$model_path-awq/llm/$model_name-w4-g128-awq.pt"
    model_path="$model_path/llm"
    set -- --vila-15
else
    set --
fi
awq() {
    python -m awq.entry --q_group_size 128 --w_bit 4 --model_path "$model_path" "$@"
}
awq "$@" --dump_awq "$calibration" --run_awq
if [ "$recipe" = text ]; then
    awq --load_awq "$calibration" --q_backend fake --tasks wikitext
fi
awq "$@" --dump_quant "$weights" --q_backend real --load_awq "$calibration"
dump_status=$?
if [ "$recipe" = text ]; then
    awq --load_quant "$weights" --tasks wikitext
else
    exit "$dump_status"
fi
