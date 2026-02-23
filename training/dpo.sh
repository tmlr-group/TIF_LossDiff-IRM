
set -euo pipefail
export WANDB_API_KEY="c229c38fb3de165b043676604e8bac88ad011777"


# 用法: ./launch_dpo.sh configs/qwen0.6b_dpo.yaml [NUM_GPUS] [MASTER_PORT]
NUM_GPUS=2
MASTER_PORT=29501

export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT=${WANDB_PROJECT:-"Influence_Analysis"}
export WANDB_MODE=offline
export ACCELERATE_LOG_LEVEL=info


# CONFIG="dpo_configs/ultra/dpo_Qwen3-8B-Base.yaml"
# echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
# deepspeed --num_gpus "$NUM_GPUS" \
#   --master_port "$MASTER_PORT" \
#   training/dpo.py --config "$CONFIG"

# CONFIG="dpo_configs/ultra/Llama-3.1-8B/dpo_Llama-3.1-8B_lossdiff-bottom10-top10_rm-bottom10-top10.yaml"
# echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
# deepspeed --num_gpus "$NUM_GPUS" \
#   --master_port "$MASTER_PORT" \
#   training/dpo.py --config "$CONFIG"

# CONFIG="dpo_configs/ultra/Llama-3.1-8B/dpo_Llama-3.1-8B_lossdiff-bottom10-top10.yaml"
# echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
# deepspeed --num_gpus "$NUM_GPUS" \
#   --master_port "$MASTER_PORT" \
#   training/dpo.py --config "$CONFIG"

# CONFIG="dpo_configs/ultra/Llama-3.1-8B/dpo_Llama-3.1-8B_rm-bottom10-top10.yaml"
# echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
# deepspeed --num_gpus "$NUM_GPUS" \
#   --master_port "$MASTER_PORT" \
#   training/dpo.py --config "$CONFIG"

# CONFIG="dpo_configs/ultra/Llama-3.1-8B/dpo_Llama-3.1-8B_rm-bottom10-top10.yaml"
# echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
# deepspeed --num_gpus "$NUM_GPUS" \
#   --master_port "$MASTER_PORT" \
#   training/dpo.py --config "$CONFIG"

# CONFIG="dpo_configs/ultra/Llama-3.1-8B/dpo_Llama-3.1-8B_valnoise0.1_lossdiff-bottom10-top10_rm-bottom10-top10.yaml"
# echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
# deepspeed --num_gpus "$NUM_GPUS" \
#   --master_port "$MASTER_PORT" \
#   training/dpo.py --config "$CONFIG"

# CONFIG="dpo_configs/ultra/Llama-3.1-8B/dpo_Llama-3.1-8B_valnoise0.2_lossdiff-bottom10-top10_rm-bottom10-top10.yaml"
# echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
# deepspeed --num_gpus "$NUM_GPUS" \
#   --master_port "$MASTER_PORT" \
#   training/dpo.py --config "$CONFIG"

# CONFIG="dpo_configs/ultra/Llama-3.1-8B/dpo_Llama-3.1-8B_valnoise0.3_lossdiff-bottom10-top10_rm-bottom10-top10.yaml"
# echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
# deepspeed --num_gpus "$NUM_GPUS" \
#   --master_port "$MASTER_PORT" \
#   training/dpo.py --config "$CONFIG"

# CONFIG="dpo_configs/ultra/Llama-3.1-8B/dpo_Llama-3.1-8B_train_val.yaml"
# echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
# deepspeed --num_gpus "$NUM_GPUS" \
#   --master_port "$MASTER_PORT" \
#   training/dpo.py --config "$CONFIG"

CONFIG="dpo_configs/ultra/Llama-3.1-8B/SLiC_Llama-3.1-8B_train_val.yaml"
echo "[INFO] Using $NUM_GPUS GPUs, config: $CONFIG"
deepspeed --num_gpus "$NUM_GPUS" \
  --master_port "$MASTER_PORT" \
  training/dpo.py --config "$CONFIG"
