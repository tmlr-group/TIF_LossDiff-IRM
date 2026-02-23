#!/usr/bin/env bash
set -euo pipefail
export WANDB_API_KEY="c229c38fb3de165b043676604e8bac88ad011777"

# 用法: ./launch_dpo.sh configs/qwen0.6b_dpo.yaml [NUM_GPUS] [MASTER_PORT]
NUM_GPUS=4
MASTER_PORT=29501

export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT="Alignment_Influence"

CONFIG="dpo_configs/ultra_tiny5k/dpo_Qwen3-0.6B-Base_ultraTiny5k.yaml"
echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
deepspeed --num_gpus "$NUM_GPUS" \
  --master_port "$MASTER_PORT" \
  training/dpo.py --config "$CONFIG"

# CONFIG="dpo_configs/dpo_Qwen3-1.7B-Base.yaml"
# echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
# deepspeed --num_gpus "$NUM_GPUS" \
#   --master_port "$MASTER_PORT" \
#   training/dpo.py --config "$CONFIG"

# CONFIG="dpo_configs/dpo_Llama-3.2-1B.yaml"
# echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
# deepspeed --num_gpus "$NUM_GPUS" \
#   --master_port "$MASTER_PORT" \
#   training/dpo.py --config "$CONFIG"
