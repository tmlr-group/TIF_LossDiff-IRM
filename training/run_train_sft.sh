set -x
export WANDB_API_KEY=c229c38fb3de165b043676604e8bac88ad011777
export WANDB_MODE="offline"
export ACCELERATE_LOG_LEVEL=info
export HYDRA_FULL_ERROR=1

echo "Runing sft on Llama-3.1-8B on UltraChat200K"
accelerate launch --num_processes 2 \
    training/train_sft_ultra200k.py \
    --config trl_config/sft_llama3.1-8b_ultra200k.yaml



