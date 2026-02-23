#!/usr/bin/env bash
set -euo pipefail

STEPS=(1 2 3 4 5)
MODELS=(
    Qwen3-0.6B-Base
    Llama-3.2-1B
)

for model in "${MODELS[@]}"; do
  for step in "${STEPS[@]}"; do
    echo "=== Processing MODEL=$model STEP=$step ==="

    # influence vs lossdiff
    python analysis/correlation/overlap_metric.py \
      --a "analysis/data_selection/${model}/IF_select60_step${step}.jsonl" \
      --b "analysis/data_selection/${model}/lossdiff_select60_step${step}.jsonl" \
      --output "analysis/data_selection/${model}/inf_lossdiff_overlap_step${step}.txt"

    # influence vs reward_margin
    python analysis/correlation/overlap_metric.py \
      --a "analysis/data_selection/${model}/IF_select60_step${step}.jsonl" \
      --b "analysis/data_selection/${model}/reward_margin_select60_step${step}.jsonl" \
      --output "analysis/data_selection/${model}/inf_rm_overlap_step${step}.txt"

    # influence vs lossdiff+rm
    python analysis/correlation/overlap_metric.py \
      --a "analysis/data_selection/${model}/IF_select60_step${step}.jsonl" \
      --b "analysis/data_selection/${model}/lossdiff_rm_select_step${step}.jsonl" \
      --output "analysis/data_selection/${model}/inf_lossdiff-rm_overlap_step${step}.txt"

  done
done
