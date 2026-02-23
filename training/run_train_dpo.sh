
# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/original_train.jsonl
# # echo "dpo-pythia410m-original_train-ultra"
# # python training/train_dpo.py \
# #     --config trl_config/dpo_pythia410m_ultrafeedback.yaml \
# #     --train_file $train_file \
# #     --output_dir /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-original_train-ultra \
# #     --beta 0.1 \
# #     --num_train_epochs 2 \
# #     --do_shuffle \
# #     --run_name dpo-pythia410m-original_train-ultra

# # echo "Runing dpo-pythia1.4b-original_train-ultra"
# # python training/train_dpo.py \
# #     --config trl_config/dpo_pythia1.4b_ultrafeedback.yaml \
# #     --train_file $train_file \
# #     --output_dir /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-original_train-ultra \
# #     --beta 0.1 \
# #     --num_train_epochs 2 \
# #     --do_shuffle \
# #     --run_name dpo-pythia1.4b-original_train-ultra

# # echo "Runing dpo-pythia2.8b-original_train-ultra"
# # python training/train_dpo.py \
# #     --config trl_config/dpo_pythia2.8b_ultrafeedback.yaml \
# #     --train_file $train_file \
# #     --output_dir /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-original_train-ultra \
# #     --beta 0.1 \
# #     --num_train_epochs 2 \
# #     --do_shuffle \
# #     --run_name dpo-pythia2.8b-original_train-ultra

# echo "Runing slic-pythia410mb-original_train-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia410m_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia410mb-original_train-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia410mb-original_train-ultra

# # echo "Runing slic-pythia1.4b-original_train-ultra"
# # python training/train_dpo.py \
# #     --config trl_config/slic_pythia1.4b_ultrafeedback.yaml \
# #     --train_file $train_file \
# #     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-original_train-ultra \
# #     --beta 0.1 \
# #     --num_train_epochs 2 \
# #     --do_shuffle \
# #     --run_name slic-pythia1.4b-original_train-ultra


# echo "Runing slic-pythia2.8b-original_train-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia2.8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-original_train-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia2.8b-original_train-ultra




set -x
export WANDB_API_KEY=c229c38fb3de165b043676604e8bac88ad011777
export WANDB_MODE="offline"
export ACCELERATE_LOG_LEVEL=info
export HYDRA_FULL_ERROR=1


echo "Runing dpo on Llama-3.1-8B on UltraFeedback Train set"
train_file=storage/dataset/ultrafeedback/train.jsonl
accelerate launch --num_processes 2 \
    training/train_dpo.py \
    --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
    --train_file $train_file \
    --output_dir storage/dpo_ckpts/dpo-llama3.1-8b_ultra \
    --beta 0.1 \
    --num_train_epochs 2 \
    --do_shuffle \
    --run_name dpo-llama3.1-8b_ultra