
set -euo pipefail
export WANDB_API_KEY="c229c38fb3de165b043676604e8bac88ad011777"


# 用法: ./launch_dpo.sh configs/qwen0.6b_dpo.yaml [NUM_GPUS] [MASTER_PORT]
NUM_GPUS=2
MASTER_PORT=29501

export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT=${WANDB_PROJECT:-"Influence_Analysis"}
export WANDB_MODE=offline
export ACCELERATE_LOG_LEVEL=info


CONFIG="dpo_configs/ultra_infdpo/dpo_Llama-3.1-8B.yaml"
echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
deepspeed --num_gpus "$NUM_GPUS" \
  --master_port "$MASTER_PORT" \
  training/inf_dpo.py --config "$CONFIG"

CONFIG="dpo_configs/ultra_infdpo/dpo_Llama-3.1-8B.yaml"
echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
deepspeed --num_gpus "$NUM_GPUS" \
  --master_port "$MASTER_PORT" \
  training/inf_dpo.py --config "$CONFIG"