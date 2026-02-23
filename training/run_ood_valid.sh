
# train_file=/root/autodl-tmp/influence/influence_eval/ultra_oasst10k/pythia410m/loss_diff/select/drop_lossdiff-top10-bottom10-reward_margin-top0-bottom30.jsonl
# echo "dpo-pythia410m-lossdiff-top10-bottom10-rm-top0-bottom30-ultra-oasst10k"
# python training/train_dpo.py \
#     --config trl_config/dpo_pythia410m_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/dpo_ckpts/OOD_val/dpo-pythia410m-lossdiff-top10-bottom10-rm-top0-bottom30-ultra-oasst10k \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-pythia410m-lossdiff-top10-bottom10-rm-top0-bottom30-ultra-oasst10k

# train_file=/root/autodl-tmp/influence/influence_eval/ultra_oasst10k/pythia1.4b/loss_diff/select/drop_lossdiff-top5-bottom30-reward_margin-top0-bottom20.jsonl
# echo "Runing dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra-oasst10k"
# python training/train_dpo.py \
#     --config trl_config/dpo_pythia1.4b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/dpo_ckpts/OOD_val/dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra-oasst10k \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra-oasst10k

# train_file=/root/autodl-tmp/influence/influence_eval/ultra_oasst10k/pythia2.8b/loss_diff/select/drop_lossdiff-top0-bottom20-reward_margin-top0-bottom20.jsonl
# echo "Runing dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra-oasst10k"
# python training/train_dpo.py \
#     --config trl_config/dpo_pythia2.8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/dpo_ckpts/OOD_val/dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra-oasst10k \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra-oasst10k







# # ###################################### ultra-goldenhh


# train_file=/root/autodl-tmp/influence/dataset/combined_val/val_ultra-goldenhh10k.jsonl
# echo "dpo-pythia410m-val-ultra-goldenhh10k"
# python training/train_dpo.py \
#     --config trl_config/dpo_pythia410m_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-val-ultra-goldenhh10k \
#     --beta 0.1 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-pythia410m-val-ultra-goldenhh10k

# train_file=/root/autodl-tmp/influence/dataset/combined_val/val_ultra-goldenhh10k.jsonl
# echo "Runing dpo-pythia1.4b-val-ultra-goldenhh10k"
# python training/train_dpo.py \
#     --config trl_config/dpo_pythia1.4b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-val-ultra-goldenhh10k \
#     --beta 0.1 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-pythia1.4b-val-ultra-goldenhh10k

# train_file=/root/autodl-tmp/influence/dataset/combined_val/val_ultra-goldenhh10k.jsonl
# echo "Runing dpo-pythia2.8b-val-ultra-goldenhh10k"
# python training/train_dpo.py \
#     --config trl_config/dpo_pythia2.8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-val-ultra-goldenhh10k \
#     --beta 0.1 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-pythia2.8b-val-ultra-goldenhh10k


# 计算 Loss Diff
echo "Runing LossDiff for pythia410m on ultra + goldenhh10k"
python influence/analyze_loss_diff.py \
    --input_file /root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl \
    --output_file /root/autodl-tmp/influence/influence_eval/ultra_goldenhh10k/pythia410m/loss_diff/loss_diff.jsonl \
    --train_model_path /root/autodl-tmp/influence/dpo_ckpts/dpo_pythia410m_ultrafeedback \
    --val_model_path /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-val-ultra-goldenhh10k \
    --ref_model_path /root/autodl-tmp/sft_outputs/sft_pythia410m_ultra200k \
    --beta 0.1 \
    --max_prompt_length 200 \
    --max_completion_length 400 \
    --batch_size 10 \
    --plot

echo "Runing LossDiff for pythia1.4b on ultra + goldenhh10k"
python influence/analyze_loss_diff.py \
    --input_file /root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl \
    --output_file /root/autodl-tmp/influence/influence_eval/ultra_goldenhh10k/pythia1.4b/loss_diff/loss_diff.jsonl \
    --train_model_path /root/autodl-tmp/influence/dpo_ckpts/dpo_pythia1.4b_ultrafeedback \
    --val_model_path /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-val-ultra-goldenhh10k \
    --ref_model_path /root/autodl-tmp/sft_outputs/sft_pythia1.4b_ultra200k \
    --beta 0.1 \
    --max_prompt_length 200 \
    --max_completion_length 400 \
    --batch_size 10 \
    --plot

echo "Runing LossDiff for pythia2.8b on ultra + goldenhh10k"
python influence/analyze_loss_diff.py \
    --input_file /root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl \
    --output_file /root/autodl-tmp/influence/influence_eval/ultra_goldenhh10k/pythia2.8b/loss_diff/loss_diff.jsonl \
    --train_model_path /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-ultra \
    --val_model_path /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-val-ultra-goldenhh10k \
    --ref_model_path /root/autodl-tmp/sft_outputs/sft_pythia2.8b_ultra200k \
    --beta 0.1 \
    --max_prompt_length 200 \
    --max_completion_length 400 \
    --batch_size 10 \
    --plot


# # ###################################### ultra-oasst-goldenhh

# train_file=/root/autodl-tmp/influence/dataset/combined_val/val_ultra-oasst10k-goldenhh10k.jsonl
# echo "dpo-pythia410m-val-ultra-oasst10k-goldenhh10k"
# python training/train_dpo.py \
#     --config trl_config/dpo_pythia410m_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-val-ultra-oasst10k-goldenhh10k \
#     --beta 0.1 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-pythia410m-val-ultra-oasst10k-goldenhh10k

# train_file=/root/autodl-tmp/influence/dataset/combined_val/val_ultra-oasst10k-goldenhh10k.jsonl
# echo "Runing dpo-pythia1.4b-val-ultra-oasst10k-goldenhh10k"
# python training/train_dpo.py \
#     --config trl_config/dpo_pythia1.4b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-val-ultra-oasst10k-goldenhh10k \
#     --beta 0.1 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-pythia1.4b-val-ultra-oasst10k-goldenhh10k

# train_file=/root/autodl-tmp/influence/dataset/combined_val/val_ultra-oasst10k-goldenhh10k.jsonl
# echo "Runing dpo-pythia2.8b-val-ultra-oasst10k-goldenhh10k"
# python training/train_dpo.py \
#     --config trl_config/dpo_pythia2.8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-val-ultra-oasst10k-goldenhh10k \
#     --beta 0.1 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name dpo-pythia2.8b-val-ultra-oasst10k-goldenhh10k

# # 计算 Loss Diff
# echo "Runing LossDiff for pythia410m on ultra + oasst10k + goldenhh10k"
# python influence/analyze_loss_diff.py \
#     --input_file /root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl \
#     --output_file /root/autodl-tmp/influence/influence_eval/ultra_oasst10k_goldenhh10k/pythia410m/loss_diff/loss_diff.jsonl \
#     --train_model_path /root/autodl-tmp/influence/dpo_ckpts/dpo_pythia410m_ultrafeedback \
#     --val_model_path /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-val-ultra-oasst10k-goldenhh10k \
#     --ref_model_path /root/autodl-tmp/sft_outputs/sft_pythia410m_ultra200k \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 10 \
#     --plot

# echo "Runing LossDiff for pythia1.4b on ultra + oasst10k + goldenhh10k"
# python influence/analyze_loss_diff.py \
#     --input_file /root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl \
#     --output_file /root/autodl-tmp/influence/influence_eval/ultra_oasst10k_goldenhh10k/pythia1.4b/loss_diff/loss_diff.jsonl \
#     --train_model_path /root/autodl-tmp/influence/dpo_ckpts/dpo_pythia1.4b_ultrafeedback \
#     --val_model_path /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-val-ultra-oasst10k-goldenhh10k \
#     --ref_model_path /root/autodl-tmp/sft_outputs/sft_pythia1.4b_ultra200k \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 10 \
#     --plot

# echo "Runing LossDiff for pythia2.8b on ultra + oasst10k + goldenhh10k"
# python influence/analyze_loss_diff.py \
#     --input_file /root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl \
#     --output_file /root/autodl-tmp/influence/influence_eval/ultra_oasst10k_goldenhh10k/pythia2.8b/loss_diff/loss_diff.jsonl \
#     --train_model_path /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-ultra \
#     --val_model_path /root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-val-ultra-oasst10k-goldenhh10k \
#     --ref_model_path /root/autodl-tmp/sft_outputs/sft_pythia2.8b_ultra200k \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 10 \
#     --plot