#!/usr/bin/env bash
set -euo pipefail

STEPS=(1 2 3 4 5)
MODELS=(
    Qwen3-0.6B-Base
    Llama-3.2-1B
)

for model in "${MODELS[@]}"; do
  for step in "${STEPS[@]}"; do
    python analysis/data_select_by2_mid_k.py \
      --input_a "analysis/lossdiff/${model}/step${step}/loss_diff.jsonl" \
      --key_a delta_dpo_loss \
      --input_b "analysis/reward_margin/${model}/step${step}/reward_margin.jsonl" \
      --key_b reward_margin \
      --keep_percent 80 \
      --output "analysis/data_selection/${model}/lossdiff_rm_select_step${step}.jsonl"
  done
done
