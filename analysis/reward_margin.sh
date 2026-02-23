#!/usr/bin/env bash
set -euo pipefail

# ============ 配置 ============
STEPS=(1 2 3 4 5)
CKPT_STEPS=(79 158 237 316 395)
MODELS=(
  Qwen3-0.6B-Base
  Llama-3.2-1B
)

DATASET="storage/dataset/ultra_probing/train.jsonl"
SCRIPT="analysis/reward_margin.py"
SFT_ROOT="storage/sft_outputs"
CKPT_ROOT="storage/dpo_analysis"
OUT_ROOT="analysis/reward_margin"
BATCH_SIZE=1
# ==============================

for model in "${MODELS[@]}"; do
  echo "==================== MODEL: ${model} ===================="

  for i in "${!STEPS[@]}"; do
    step="${STEPS[$i]}"
    ckpt="${CKPT_STEPS[$i]}"

    train_model_path="${CKPT_ROOT}/${model}/train-ultra_prob/checkpoint-${ckpt}"
    ref_model_path="${SFT_ROOT}/sft_${model}_ultra200k"
    output_file="${OUT_ROOT}/${model}/step${step}/reward_margin.jsonl"

    mkdir -p "$(dirname "$output_file")"

    echo "[RUN] model=${model}, step=${step}, ckpt=${ckpt}"
    python "${SCRIPT}" \
      --input_file "${DATASET}" \
      --output_file "${output_file}" \
      --model_path "${train_model_path}" \
      --ref_model_path "${ref_model_path}" \
      --batch_size "${BATCH_SIZE}" \
      --plot
    echo
  done
done

echo "reward margin done!"
