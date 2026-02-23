# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl
# echo "Runing slic-pythia2.8b-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia2.8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia2.8b-ultra


# echo "Runing slic-pythia2.8b-ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia2.8b_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia2.8b_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_slic-pythia2.8b_Vicuna.jsonl \
#     --batch_size 64



# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/val.jsonl
# echo "Runing slic-pythia2.8b-val-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia2.8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-val-ultra \
#     --beta 0.1 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name slic-pythia2.8b-val-ultra

# echo "Runing SLiC LossDiff for pythia2.8b on ultra"
# python influence/analyze_slic_loss_diff.py \
#     --input_file /root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl \
#     --output_file /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia2.8b-slic/loss_diff.jsonl \
#     --train_model_path /root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-ultra \
#     --val_model_path /root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-val-ultra \
#     --ref_model_path /root/autodl-tmp/sft_outputs/sft_pythia2.8b_ultra200k \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 10 \
#     --plot

# python influence/filter_lossdiff_vs_rm.py \
#     --input_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia2.8b-slic/loss_diff.jsonl \
#     --output_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia2.8b-slic/select \
#     --drop_top_delta_percent 0 \
#     --drop_bottom_delta_percent 20 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 20


# train_file=/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia2.8b-slic/select/drop_lossdiff-top0-bottom20-reward_margin-top0-bottom20.jsonl
# echo "Runing slic-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia2.8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra


# # infer
# echo "Runing slic-pythia2.8b-lossdiff-bottom20-rm-bottom20_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-lossdiff-bottom20-rm-bottom20_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia2.8b-lossdiff-bottom20-rm-bottom20_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-lossdiff-bottom20-rm-bottom20_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia2.8b-lossdiff-bottom20-rm-bottom20_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_slic-pythia2.8b-lossdiff-bottom20-rm-bottom20_Vicuna.jsonl \
#     --batch_size 64


# python influence/filter_lossdiff_vs_rm.py \
#     --input_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia2.8b-slic/loss_diff.jsonl \
#     --output_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia2.8b-slic/select \
#     --drop_top_delta_percent 0 \
#     --drop_bottom_delta_percent 20 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 0


# train_file=/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia2.8b-slic/select/drop_lossdiff-top0-bottom20-reward_margin-top0-bottom0.jsonl
# echo "Runing slic-pythia2.8b-lossdiff-bottom20-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia2.8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-lossdiff-bottom20-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia2.8b-lossdiff-bottom20-ultra


# # infer
# echo "Runing slic-pythia2.8b-lossdiff-bottom20-ultra_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-lossdiff-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-lossdiff-bottom20_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia2.8b-lossdiff-bottom20_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-lossdiff-bottom20_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia2.8b-lossdiff-bottom20_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_slic-pythia2.8b-lossdiff-bottom20_Vicuna.jsonl \
#     --batch_size 64



# python influence/filter_lossdiff_vs_rm.py \
#     --input_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia2.8b-slic/loss_diff.jsonl \
#     --output_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia2.8b-slic/select \
#     --drop_top_delta_percent 0 \
#     --drop_bottom_delta_percent 0 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 20


# train_file=/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia2.8b-slic/select/drop_lossdiff-top0-bottom0-reward_margin-top0-bottom20.jsonl
# echo "Runing slic-pythia2.8b-rm-bottom20-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia2.8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-rm-bottom20-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia2.8b-rm-bottom20-ultra



# # infer
# echo "Runing slic-pythia2.8b-rm-bottom20_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-rm-bottom20_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia2.8b-rm-bottom20_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-rm-bottom20_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia2.8b-rm-bottom20_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_slic-pythia2.8b-rm-bottom20_Vicuna.jsonl \
#     --batch_size 64


# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/train_GPT4_topK_64.jsonl
# echo "Runing slic-pythia2.8b-GPT4-TopK64-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia2.8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-GPT4-TopK64-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia2.8b-GPT4-TopK64-ultra

# # infer
# echo "Runing slic-pythia2.8b-GPT4-TopK64-ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-GPT4-TopK64-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-GPT4-TopK64_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia2.8b-GPT4-TopK64_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-GPT4-TopK64_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia2.8b-GPT4-TopK64_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_slic-pythia2.8b-GPT4-TopK64_Vicuna.jsonl \
#     --batch_size 64



# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/train_RM1.4b_topK_64.jsonl
# echo "Runing slic-pythia2.8b-RM-TopK64-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia2.8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-RM-TopK64-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia2.8b-RM-TopK64-ultra

# infer
echo "Runing slic-pythia2.8b-RM-TopK64_ultra"
model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-RM-TopK64-ultra
input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-RM-TopK64_ultra.jsonl \
    --batch_size 64

echo "Runing slic-pythia2.8b-RM-TopK64_AlpacaEval"
input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-RM-TopK64_AlpacaEval.jsonl \
    --batch_size 64

echo "Runing slic-pythia2.8b-RM-TopK64_Vicuna"
input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_slic-pythia2.8b-RM-TopK64_Vicuna.jsonl \
    --batch_size 64

# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/train_random_64.jsonl
# echo "Runing slic-pythia2.8b-Random64-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia2.8b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-Random64-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia2.8b-Random64-ultra

# infer
echo "Runing slic-pythia2.8b-Random64_ultra"
model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-Random64-ultra
input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-Random64_ultra.jsonl \
    --batch_size 64

echo "Runing slic-pythia2.8b-Random64_AlpacaEval"
input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-Random64_AlpacaEval.jsonl \
    --batch_size 64

echo "Runing slic-pythia2.8b-Random64_Vicuna"
input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_slic-pythia2.8b-Random64_Vicuna.jsonl \
    --batch_size 64







