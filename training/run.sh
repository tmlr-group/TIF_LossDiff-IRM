set -x
export WANDB_API_KEY=c229c38fb3de165b043676604e8bac88ad011777
# export WANDB_MODE="offline"
export ACCELERATE_LOG_LEVEL=info
export HYDRA_FULL_ERROR=1

# echo "Runing sft on Qwen3-0.6B-Base on UltraChat200K"
# accelerate launch --num_processes 4 \
#     training/train_sft_ultra200k.py \
#     --config trl_config/sft_qwen3-0.6b-base_ultra200k.yaml

# echo "Runing sft on Qwen3-1.7B-Base on UltraChat200K"
# accelerate launch --num_processes 4 \
#     training/train_sft_ultra200k.py \
#     --config trl_config/sft_qwen3-1.7b-base_ultra200k.yaml


# echo "Runing sft on Qwen3-4-Base on UltraChat200K"
# accelerate launch --num_processes 4 \
#     training/train_sft_ultra200k.py \
#     --config trl_config/sft_qwen3-4b-base_ultra200k.yaml

# echo "Runing sft on Llama3.2-3B on UltraChat200K"
# accelerate launch --num_processes 4 \
#     training/train_sft_ultra200k.py \
#     --config trl_config/sft_llama-3.2-3b_ultra200k.yaml

echo "Runing sft on Llama3.2-1B on UltraChat200K"
accelerate launch --num_processes 4 \
    training/train_sft_ultra200k.py \
    --config trl_config/sft_llama-3.2-1b_ultra200k.yaml

# echo "Runing sft on Llama3.2-3B on UltraChat200K"
# accelerate launch --num_processes 4 \
#     training/train_sft_ultra200k.py \
#     --config trl_config/sft_llama-3.2-3b_ultra200k.yaml

# echo "Runing sft on Qwen3-8B-Base on UltraChat200K"
# accelerate launch --num_processes 4 \
#     training/train_sft_ultra200k.py \
#     --config trl_config/sft_qwen3-8b-base_ultra200k.yaml


# echo "Runing dpo on Qwen3-8B-Base on UltraFeedback Train set"
# train_file=storage/dataset/ultrafeedback/train.jsonl
# accelerate launch --num_processes 4 \
#     training/train_dpo.py \
#     --config trl_config/dpo_qwen3-8b-base_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-qwen3-8b-base-ultra-lr2e-4 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-qwen3-8b-base-ultra-lr2e-4


# train_file=storage/dataset/ultrafeedback/val.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b_ultra-val

# python influence/analyze_loss_diff.py

# bash influence/loss_diff_lora.sh

# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/select/drop_lossdiff-top0-bottom0-reward_margin-top0-bottom10.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-rm-bottom10 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-rm-bottom10

# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/select/drop_lossdiff-top0-bottom0-reward_margin-top0-bottom20.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-rm-bottom20 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-rm-bottom20


# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/select/drop_lossdiff-top0-bottom0-reward_margin-top0-bottom30.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-rm-bottom30 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-rm-bottom30


# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/select/drop_lossdiff-top0-bottom10-reward_margin-top0-bottom0.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-lossdiff-bottom10 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-lossdiff-bottom10


# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/select/drop_lossdiff-top0-bottom20-reward_margin-top0-bottom0.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-lossdiff-bottom20 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-lossdiff-bottom20


# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/select/drop_lossdiff-top0-bottom30-reward_margin-top0-bottom0.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-lossdiff-bottom30 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-lossdiff-bottom30


# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/select/drop_lossdiff-top5-bottom0-reward_margin-top0-bottom0.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-lossdiff-top5 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-lossdiff-top5

# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/select/drop_lossdiff-top10-bottom0-reward_margin-top0-bottom0.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-lossdiff-top10 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-lossdiff-top10


# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/select/drop_lossdiff-top5-bottom20-reward_margin-top0-bottom20.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-lossdiff-top5-bottom20-rm-bottom20 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-lossdiff-top5-bottom20-rm-bottom20


# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/select/drop_lossdiff-top0-bottom20-reward_margin-top0-bottom20.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-lossdiff-bottom20-rm-bottom20 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-lossdiff-bottom20-rm-bottom20


# train_file=storage/dataset/ultrafeedback/train_GPT4_topK_64.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-GPT4-topK64 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-GPT4-topK64


# train_file=storage/dataset/ultrafeedback/train_RM1.4b_topK_64.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-RM1.4b-topK64 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-RM1.4b-topK64

# train_file=storage/dataset/ultrafeedback/train_curriGPT4.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-CurriDPO-topK64 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-CurriDPO-topK64


# train_file=storage/dataset/ultrafeedback/val_noise0.4.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val-noise0.4 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b_ultra-val-noise0.4

# python influence/analyze_loss_diff.py \
#     --input_file storage/dataset/ultrafeedback/train.jsonl \
#     --output_file storage/influence_eval/ultrafeedback/Llama-3.1-8B/loss_diff_noise0.4/loss_diff.jsonl \
#     --train_model_path storage/dpo_ckpts/dpo-llama3.1-8b-noIns_ultra-lr2e-4 \
#     --val_model_path storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val-noise0.4 \
#     --ref_model_path storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 1 \
#     --plot --use_lora

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/influence_eval/ultrafeedback/Llama-3.1-8B/loss_diff_noise0.4/loss_diff.jsonl \
#     --output_path storage/influence_eval/ultrafeedback/Llama-3.1-8B/val-noise0.4_select \
#     --drop_top_delta_percent 0 \
#     --drop_bottom_delta_percent 20 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 20 --plot

# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/val-noise0.4_select/drop_lossdiff-top0-bottom20-reward_margin-top0-bottom20.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-noise0.4-lossdiff-bottom20-rm-bottom20 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-noise0.4-lossdiff-bottom20-rm-bottom20









# train_file=storage/dataset/ultrafeedback/val_noise0.1.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val-noise0.1 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b_ultra-val-noise0.1

# python influence/analyze_loss_diff.py \
#     --input_file storage/dataset/ultrafeedback/train.jsonl \
#     --output_file storage/influence_eval/ultrafeedback/Llama-3.1-8B/loss_diff_noise0.1/loss_diff.jsonl \
#     --train_model_path storage/dpo_ckpts/dpo-llama3.1-8b-noIns_ultra-lr2e-4 \
#     --val_model_path storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val-noise0.1 \
#     --ref_model_path storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 1 \
#     --plot --use_lora

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/influence_eval/ultrafeedback/Llama-3.1-8B/loss_diff_noise0.1/loss_diff.jsonl \
#     --output_path storage/influence_eval/ultrafeedback/Llama-3.1-8B/val-noise0.1_select \
#     --drop_top_delta_percent 0 \
#     --drop_bottom_delta_percent 20 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 20 --plot

# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/val-noise0.1_select/drop_lossdiff-top0-bottom20-reward_margin-top0-bottom20.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-noise0.1-lossdiff-bottom20-rm-bottom20 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-noise0.1-lossdiff-bottom20-rm-bottom20





# train_file=storage/dataset/ultrafeedback/val_noise0.2.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val-noise0.2 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b_ultra-val-noise0.2

# python influence/analyze_loss_diff.py \
#     --input_file storage/dataset/ultrafeedback/train.jsonl \
#     --output_file storage/influence_eval/ultrafeedback/Llama-3.1-8B/loss_diff_noise0.2/loss_diff.jsonl \
#     --train_model_path storage/dpo_ckpts/dpo-llama3.1-8b-noIns_ultra-lr2e-4 \
#     --val_model_path storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val-noise0.2 \
#     --ref_model_path storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 1 \
#     --plot --use_lora

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/influence_eval/ultrafeedback/Llama-3.1-8B/loss_diff_noise0.2/loss_diff.jsonl \
#     --output_path storage/influence_eval/ultrafeedback/Llama-3.1-8B/val-noise0.2_select \
#     --drop_top_delta_percent 0 \
#     --drop_bottom_delta_percent 20 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 20 --plot

# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/val-noise0.2_select/drop_lossdiff-top0-bottom20-reward_margin-top0-bottom20.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-noise0.2-lossdiff-bottom20-rm-bottom20 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-noise0.2-lossdiff-bottom20-rm-bottom20





# train_file=storage/dataset/ultrafeedback/val_noise0.3.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val-noise0.3 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b_ultra-val-noise0.3

# python influence/analyze_loss_diff.py \
#     --input_file storage/dataset/ultrafeedback/train.jsonl \
#     --output_file storage/influence_eval/ultrafeedback/Llama-3.1-8B/loss_diff_noise0.3/loss_diff.jsonl \
#     --train_model_path storage/dpo_ckpts/dpo-llama3.1-8b-noIns_ultra-lr2e-4 \
#     --val_model_path storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val-noise0.3 \
#     --ref_model_path storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 1 \
#     --plot --use_lora

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/influence_eval/ultrafeedback/Llama-3.1-8B/loss_diff_noise0.3/loss_diff.jsonl \
#     --output_path storage/influence_eval/ultrafeedback/Llama-3.1-8B/val-noise0.3_select \
#     --drop_top_delta_percent 0 \
#     --drop_bottom_delta_percent 20 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 20 --plot

# train_file=storage/influence_eval/ultrafeedback/Llama-3.1-8B/val-noise0.3_select/drop_lossdiff-top0-bottom20-reward_margin-top0-bottom20.jsonl
# accelerate launch --num_processes 2 \
#     training/train_dpo.py \
#     --config trl_config/dpo_llama3.1-8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir storage/dpo_ckpts/dpo-llama3.1-8b-noise0.3-lossdiff-bottom20-rm-bottom20 \
#     --beta 0.1 \
#     --learning_rate 2.0e-4 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-llama3.1-8b-noise0.3-lossdiff-bottom20-rm-bottom20


# bash vllm_generate/infer_lora.sh

# bash winrate_eval/run_winrate_local.sh

# bash winrate_eval/run_single_local.sh

