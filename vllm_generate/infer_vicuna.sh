# # ############################################################# Pythia 410M #################################################################
# echo "Runing sft-pythia410m-Vicuna"
# model_path=/root/autodl-tmp/sft_outputs/sft_pythia410m_ultra200k
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_sft-pythia410m-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo_pythia410m_ultrafeedback
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-Vicuna.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia410m-Random56-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-Random56-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-Random56-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-GPT4-TopK56-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-GPT4-TopK56-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-GPT4-TopK56-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-RM-TopK56-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-RM-TopK56-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-RM-TopK56-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing (G) dpo-pythia410m-lossdiff-top10-bottom10-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-lossdiff-top10-bottom10-pythia410m-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-lossdiff-top10-bottom10-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing (C) dpo-pythia410m-rm-bottom30-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-rm-bottom30-Vicuna.jsonl \
#     --batch_size 64


# echo "Runing (G+C) dpo-pythia410m-lossdiff-top10-bottom10-rm-bottom30-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-lossdiff-top10-bottom10-rm-bottom30-pythia410m-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-lossdiff-top10-bottom10-rm-bottom30-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing (G) dpo-pythia410m-infl-top10-bottom10-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-infl-top10-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-infl-top10-bottom10-Vicuna.jsonl \
#     --batch_size 64


# echo "Runing (G+C) dpo-pythia410m-infl-top10-bottom10-rm-bottom30-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-infl-top10-bottom10-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-infl-top10-bottom10-rm-bottom30-Vicuna.jsonl \
#     --batch_size 64

# # ############################################################# Pythia 1.4b #################################################################
# echo "Runing sft-pythia1.4b-Vicuna"
# model_path=/root/autodl-tmp/sft_outputs/sft_pythia1.4b_ultra200k
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_sft-pythia1.4b-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo_pythia1.4b_ultrafeedback
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing (C) dpo-pythia1.4b-rm-bottom20-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-rm-bottom20-Vicuna.jsonl \
#     --batch_size 64


# echo "Runing (G+C) dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-top5-bottom30-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top5-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-lossdiff-top5-bottom30-Vicuna.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia1.4b-Random52-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-Random52-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-Random52-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-GPT4-TopK52-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-GPT4-TopK52-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-GPT4-TopK52-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-RM-TopK52-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-RM-TopK52-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-RM-TopK52-Vicuna.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia1.4b-infl-top5-bottom30-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-infl-top5-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-infl-top5-bottom30-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-infl-top5-bottom30-rm-bottom20-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-infl-top5-bottom30-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-infl-top5-bottom30-rm-bottom20-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-infl-top5-bottom30-rm-bottom20-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-infl-top5-bottom30-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-infl-top5-bottom30-rm-bottom20-Vicuna.jsonl \
#     --batch_size 64

# # ############################################################# Pythia 2.8b #################################################################
# echo "Runing sft-pythia2.8b-Vicuna"
# model_path=/root/autodl-tmp/sft_outputs/sft_pythia2.8b_ultra200k
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_sft-pythia2.8b-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_dpo-pythia2.8b-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-Random64-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-Random64-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_dpo-pythia2.8b-Random64-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-GPT4-TopK64-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-GPT4-TopK64-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_dpo-pythia2.8b-GPT4-TopK64-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-RM-TopK64-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-RM-TopK64-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_dpo-pythia2.8b-RM-TopK64-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing (G) dpo-pythia2.8b-lossdiff-bottom20-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_dpo-pythia2.8b-lossdiff-bottom20-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing (C) dpo-pythia2.8b-rm-bottom20-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_dpo-pythia2.8b-rm-bottom20-Vicuna.jsonl \
#     --batch_size 64

# echo "Runing (G+C) dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-Vicuna.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia410m-lossdiff-top10-bottom10-rm-top0-bottom30-ultra-oasst-Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-lossdiff-top10-bottom10-rm-top0-bottom30-ultra-oasst
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-lossdiff-top10-bottom10-rm-top0-bottom30-ultra-oasst-Vicuna.jsonl \
#     --batch_size 64


echo "Runing dpo-pythia1.4b-lossdiff-top5-bottom30-rm-top0-bottom20-ultra-oasst-Vicuna"
model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top5-bottom30-rm-top0-bottom20-ultra-oasst
input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-lossdiff-top5-bottom30-rm-top0-bottom20-ultra-oasst-Vicuna.jsonl \
    --batch_size 64
