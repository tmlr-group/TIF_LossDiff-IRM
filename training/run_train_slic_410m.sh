# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl
# echo "Runing slic-pythia410m-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia410m_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia410m-ultra


# echo "Runing slic-pythia410m-ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m_AlpacaEval"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m_Vicuna"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_slic-pythia410m_Vicuna.jsonl \
#     --batch_size 64



# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/val.jsonl
# echo "Runing slic-pythia410m-val-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia410m_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-val-ultra \
#     --beta 0.1 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name slic-pythia410m-val-ultra

# echo "Runing SLiC LossDiff for pythia410m on ultra"
# python influence/analyze_slic_loss_diff.py \
#     --input_file /root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl \
#     --output_file /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia410m-slic/loss_diff.jsonl \
#     --train_model_path /root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-ultra \
#     --val_model_path /root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-val-ultra \
#     --ref_model_path /root/autodl-tmp/sft_outputs/sft_pythia410m_ultra200k \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 20 \
#     --plot

# python influence/filter_lossdiff_vs_rm.py \
#     --input_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia410m-slic/loss_diff.jsonl \
#     --output_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia410m-slic/select \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 30


# train_file=/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia410m-slic/select/drop_lossdiff-top10-bottom10-reward_margin-top0-bottom30.jsonl
# echo "Runing slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia410m_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30-ultra


# # infer
# echo "Runing slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30_AlpacaEval"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30_Vicuna"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30_Vicuna.jsonl \
#     --batch_size 64


# python influence/filter_lossdiff_vs_rm.py \
#     --input_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia410m-slic/loss_diff.jsonl \
#     --output_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia410m-slic/select \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 0


# train_file=/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia410m-slic/select/drop_lossdiff-top10-bottom10-reward_margin-top0-bottom0.jsonl
# echo "Runing slic-pythia410m-lossdiff-top10-bottom10-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia410m_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-lossdiff-top10-bottom10-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia410m-lossdiff-top10-bottom10-ultra


# # infer
# echo "Runing slic-pythia410m-lossdiff-top10-bottom10_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-lossdiff-top10-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-lossdiff-top10-bottom10_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-lossdiff-top10-bottom10_AlpacaEval"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-lossdiff-top10-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-lossdiff-top10-bottom10_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-lossdiff-top10-bottom10_Vicuna"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-lossdiff-top10-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_slic-pythia410m-lossdiff-top10-bottom10_Vicuna.jsonl \
#     --batch_size 64



# python influence/filter_lossdiff_vs_rm.py \
#     --input_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia410m-slic/loss_diff.jsonl \
#     --output_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia410m-slic/select \
#     --drop_top_delta_percent 0 \
#     --drop_bottom_delta_percent 0 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 30


# train_file=/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia410m-slic/select/drop_lossdiff-top0-bottom0-reward_margin-top0-bottom30.jsonl
# echo "Runing slic-pythia410m-rm-bottom30-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia410m_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-rm-bottom30-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia410m-rm-bottom30-ultra



# # infer
# echo "Runing slic-pythia410m-rm-bottom30_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-rm-bottom30_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-rm-bottom30_AlpacaEval"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-rm-bottom30_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-rm-bottom30_Vicuna"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_slic-pythia410m-rm-bottom30_Vicuna.jsonl \
#     --batch_size 64


# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/train_GPT4_topK_56.jsonl
# echo "Runing slic-pythia410m-GPT4-TopK56-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia410m_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-GPT4-TopK56-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia410m-GPT4-TopK56-ultra

# # infer
# echo "Runing slic-pythia410m-GPT4-TopK56_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-GPT4-TopK56-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-GPT4-TopK56_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-GPT4-TopK56_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-GPT4-TopK56_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-GPT4-TopK56_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_slic-pythia410m-GPT4-TopK56_Vicuna.jsonl \
#     --batch_size 64



# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/train_RM1.4b_topK_56.jsonl
# echo "Runing slic-pythia410m-RM-TopK56-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia410m_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-RM-TopK56-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia410m-RM-TopK56-ultra

# # infer
# echo "Runing slic-pythia410m-RM-TopK56_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-RM-TopK56-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-RM-TopK56_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-RM-TopK56_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-RM-TopK56_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-RM-TopK56_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_slic-pythia410m-RM-TopK56_Vicuna.jsonl \
#     --batch_size 64

train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/train_random_56.jsonl
echo "Runing slic-pythia410m-Random56-ultra"
python training/train_dpo.py \
    --config trl_config/slic_pythia410m_ultrafeedback.yaml \
    --train_file $train_file \
    --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-Random56-ultra \
    --beta 0.1 \
    --num_train_epochs 2 \
    --do_shuffle \
    --run_name slic-pythia410m-Random56-ultra

# infer
echo "Runing slic-pythia410m-Random56_ultra"
model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-Random56-ultra
input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-Random56_ultra.jsonl \
    --batch_size 64

echo "Runing slic-pythia410m-Random56_AlpacaEval"
input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-Random56_AlpacaEval.jsonl \
    --batch_size 64

echo "Runing slic-pythia410m-Random56_Vicuna"
input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_slic-pythia410m-Random56_Vicuna.jsonl \
    --batch_size 64





