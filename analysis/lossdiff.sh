#!/usr/bin/env bash
set -euo pipefail

# ============ 配置 ============
STEPS=(1 2 3 4 5)
CKPT_STEPS=(79 158 237 316 395)
MODELS=(
  "Qwen3-0.6B-Base"
  "Llama-3.2-1B"
)

DATASET="storage/dataset/ultra_probing/train.jsonl"
SCRIPT="analysis/lossdiff.py"
CKPT_ROOT="storage/dpo_analysis"
VAL_ROOT="storage/dpo_analysis"
SFT_ROOT="storage/sft_outputs"
OUT_ROOT="analysis/lossdiff"
BATCH_SIZE=1
# ==============================

for model in "${MODELS[@]}"; do
  echo "==================== MODEL: ${model} ===================="

  for i in "${!STEPS[@]}"; do
    step="${STEPS[$i]}"
    ckpt="${CKPT_STEPS[$i]}"

    train_model_path="${CKPT_ROOT}/${model}/train-ultra_prob/checkpoint-${ckpt}"
    val_model_path="${VAL_ROOT}/${model}/val-ultra_prob"
    ref_model_path="${SFT_ROOT}/sft_${model}_ultra200k"
    output_file="${OUT_ROOT}/${model}/step${step}/loss_diff.jsonl"

    mkdir -p "$(dirname "$output_file")"

    echo "[RUN] model=${model}, step=${step}, ckpt=${ckpt}"
    echo "      train_model=${train_model_path}"
    echo "      val_model  =${val_model_path}"
    echo "      ref_model =${ref_model_path}"
    echo "      output    =${output_file}"

    python "${SCRIPT}" \
      --input_file "${DATASET}" \
      --output_file "${output_file}" \
      --train_model_path "${train_model_path}" \
      --val_model_path "${val_model_path}" \
      --ref_model_path "${ref_model_path}" \
      --batch_size "${BATCH_SIZE}" \
      --plot
    echo
  done
done

echo "lossdiff done!"
