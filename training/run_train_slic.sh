train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/train.jsonl
echo "Runing slic-pythia1.4b-ultra"
python training/train_dpo.py \
    --config trl_config/slic_pythia1.4b_ultrafeedback.yaml \
    --train_file $train_file \
    --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-ultra \
    --beta 0.1 \
    --num_train_epochs 2 \
    --do_shuffle \
    --run_name slic-pythia1.4b-ultra-beta

# bash vllm_generate/infer.sh

# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/val.jsonl
# echo "Runing slic-pythia1.4b-val-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia1.4b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-val-ultra \
#     --beta 0.1 \
#     --num_train_epochs 1 \
#     --do_shuffle \
#     --run_name slic-pythia1.4b-val-ultra

# bash influence/loss_diff_slic.sh

# python influence/filter_lossdiff_vs_rm.py \
#     --input_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia1.4b-slic/loss_diff.jsonl \
#     --output_path /root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia1.4b-slic/select \
#     --drop_top_delta_percent 5 \
#     --drop_bottom_delta_percent 30 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 20


# train_file=/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia1.4b-slic/select/drop_lossdiff-top5-bottom30-reward_margin-top0-bottom20.jsonl
# echo "Runing slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia1.4b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra

# bash vllm_generate/infer.sh

# # bash winrate_eval/run_winrate.sh

# train_file=/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia1.4b-slic/select/drop_lossdiff-top5-bottom30-reward_margin-top0-bottom0.jsonl
# echo "Runing slic-pythia1.4b-lossdiff-top5-bottom30-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia1.4b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-lossdiff-top5-bottom30-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia1.4b-lossdiff-top5-bottom30-ultra


# # infer
# echo "Runing slic-pythia1.4b-lossdiff-top5-bottom30_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-lossdiff-top5-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-lossdiff-top5-bottom30_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-lossdiff-top5-bottom30_AlpacaEval"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-lossdiff-top5-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-lossdiff-top5-bottom30_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-lossdiff-top5-bottom30_Vicuna"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-lossdiff-top5-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_slic-pythia1.4b-lossdiff-top5-bottom30_Vicuna.jsonl \
#     --batch_size 64


# # train
# train_file=/root/autodl-tmp/influence/influence_eval/ultrafeedback/pythia1.4b-slic/select/drop_lossdiff-top0-bottom0-reward_margin-top0-bottom20.jsonl
# echo "Runing slic-pythia1.4b-lossdiff-rm-bottom20-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia1.4b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-lossdiff-rm-bottom20-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia1.4b-lossdiff-rm-bottom20-ultra


# # infer
# echo "Runing slic-pythia1.4b-lossdiff-rm-bottom20_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-lossdiff-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-lossdiff-rm-bottom20_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-lossdiff-rm-bottom20_AlpacaEval"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-lossdiff-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-lossdiff-rm-bottom20_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-lossdiff-rm-bottom20_Vicuna"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-lossdiff-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_slic-pythia1.4b-lossdiff-rm-bottom20_Vicuna.jsonl \
#     --batch_size 64


# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/train_GPT4_topK_52.jsonl
# echo "Runing slic-pythia1.4b-GPT4-TopK52-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia1.4b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-GPT4-TopK52-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia1.4b-GPT4-TopK52-ultra

# # infer
# echo "Runing slic-pythia1.4b-GPT4-TopK52_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-GPT4-TopK52-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-GPT4-TopK52_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-GPT4-TopK52_AlpacaEval"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-GPT4-TopK52-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-GPT4-TopK52_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-GPT4-TopK52_Vicuna"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-GPT4-TopK52-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_slic-pythia1.4b-GPT4-TopK52_Vicuna.jsonl \
#     --batch_size 64



# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/train_RM1.4b_topK_52.jsonl
# echo "Runing slic-pythia1.4b-RM-TopK52-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia1.4b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-RM-TopK52-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia1.4b-RM-TopK52-ultra


# # infer
# echo "Runing slic-pythia1.4b-RM-TopK52_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-RM-TopK52-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-RM-TopK52_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-RM-TopK52_AlpacaEval"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-RM-TopK52-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-RM-TopK52_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-RM-TopK52_Vicuna"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-RM-TopK52-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_slic-pythia1.4b-RM-TopK52_Vicuna.jsonl \
#     --batch_size 64




# train_file=/root/autodl-tmp/influence/dataset/ultrafeedback/train_random_52.jsonl
# echo "Runing slic-pythia1.4b-Random52-ultra"
# python training/train_dpo.py \
#     --config trl_config/slic_pythia1.4b_ultrafeedback.yaml \
#     --train_file $train_file \
#     --output_dir /root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-Random52-ultra \
#     --beta 0.1 \
#     --num_train_epochs 2 \
#     --do_shuffle \
#     --run_name slic-pythia1.4b-Random52-ultra


# # infer
# echo "Runing slic-pythia1.4b-Random52_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-Random52-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-Random52_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-Random52_AlpacaEval"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-Random52-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-Random52_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-Random52_Vicuna"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-Random52-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_slic-pythia1.4b-Random52_Vicuna.jsonl \
#     --batch_size 64