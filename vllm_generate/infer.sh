# echo "Runing sft_Llama-3.1-8B_ultra200k_merged on Ultrafeedback"
# model_path=storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged
# input_path=storage/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B_ultra.jsonl \
#     --batch_size 128 --tensor_parallel_size 2


# echo "Runing sft_Llama-3.1-8B_ultra200k_merged on AlpacaEval"
# model_path=storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged
# input_path=storage/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B_AlpacaEval.jsonl \
#     --batch_size 128 --tensor_parallel_size 2

# echo "Runing sft_Llama-3.1-8B_ultra200k_merged on Vicuna-bench"
# model_path=storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged
# input_path=storage/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B_Vicuna.jsonl \
#     --batch_size 128 --tensor_parallel_size 2



echo "Runing sft_Qwen3-8B-Base_ultra200k_merged on Ultrafeedback"
model_path=storage/sft_outputs/sft_Qwen3-8B-Base_ultra200k_merged
input_path=storage/dataset/ultrafeedback/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_ultra.jsonl \
    --batch_size 128 --tensor_parallel_size 2


echo "Runing sft_Qwen3-8B-Base_ultra200k_merged on AlpacaEval"
model_path=storage/sft_outputs/sft_Qwen3-8B-Base_ultra200k_merged
input_path=storage/dataset/AlpacaEval/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_AlpacaEval.jsonl \
    --batch_size 128 --tensor_parallel_size 2

echo "Runing sft_Qwen3-8B-Base_ultra200k_merged on Vicuna-bench"
model_path=storage/sft_outputs/sft_Qwen3-8B-Base_ultra200k_merged
input_path=storage/dataset/vicuna_bench/test.jsonl
python vllm_generate/vllm_infer.py \
    --model_path $model_path \
    --tokenizer_path $model_path \
    --input_path $input_path \
    --output_path model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_Vicuna.jsonl \
    --batch_size 128 --tensor_parallel_size 2



# input_path=storage/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path storage/model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B-noInst-Alpaca.jsonl \
#     --batch_size 128


# input_path=storage/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path storage/model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B-noInst-Vicuna.jsonl \
#     --batch_size 128



# echo "Runing dpo_Llama-3.1-8B on Ultrafeedback"
# model_path=storage/dpo_ckpts/dpo-llama3.1-8b_ultra-lr2e-4_merged
# input_path=storage/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-lr2e-4-noInst_merged-ultra.jsonl \
#     --batch_size 128

# echo "Runing dpo_Llama-3.1-8B on Alpaca"
# input_path=storage/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-lr2e-4-noInst_merged-Alpaca.jsonl \
#     --batch_size 128

# echo "Runing dpo_Llama-3.1-8B on Vicuna"
# input_path=storage/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-lr2e-4-noInst_merged-Vicuna.jsonl \
#     --batch_size 128


# ####################################################Pythia410M##########################################
# echo "Runing dpo_ckpts/dpo-pythia410m-RM-TopK56-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-RM-TopK56-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-RM-TopK56-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo_ckpts/dpo-pythia410m-RM-TopK56-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-RM-TopK56-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-RM-TopK56-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia410m-GPT4-TopK56-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-GPT4-TopK56-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-GPT4-TopK56-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-GPT4-TopK56-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-GPT4-TopK56-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-GPT4-TopK56-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-Random56-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-Random56-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-Random56-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-Random56-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-Random56-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-Random56-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia410m-infl-top10-bottom10-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-infl-top10-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-infl-top10-bottom10-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-infl-top10-bottom10-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-infl-top10-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-infl-top10-bottom10-AlpacaEval.jsonl \
#     --batch_size 64



# echo "Runing dpo-pythia410m-infl-top10-bottom10-rm-bottom30-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-infl-top10-bottom10-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-infl-top10-bottom10-rm-bottom30-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-infl-top10-bottom10-rm-bottom30-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-infl-top10-bottom10-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-infl-top10-bottom10-rm-bottom30-AlpacaEval.jsonl \
#     --batch_size 64




# ###########################################Pythia2.8B############################################

# echo "Runing dpo-pythia2.8b-lossdiff-bottom30-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-bottom30-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-bottom30-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-bottom30-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-top5-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-top5-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-top5-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-top5-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-top5-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-top5-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-top10-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-top10-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-top10-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-top10-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-top10-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-top10-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia2.8b-lossdiff-top20-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-top20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-top20-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-top20-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-top20-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-top20-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia2.8b-rm-bottom10-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-rm-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-rm-bottom10-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-rm-bottom10-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-rm-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia2.8b-rm-bottom10-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-rm-bottom20-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-rm-bottom20-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-rm-bottom20-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-rm-bottom20-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-rm-bottom30-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-rm-bottom30-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-rm-bottom30-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-rm-bottom30-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-top0-bottom10-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-top0-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-top0-bottom10-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-top0-bottom10-ultra-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-top0-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-top0-bottom10-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-top0-bottom20-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-top0-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-top0-bottom20-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-top0-bottom20-ultra-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-top0-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-top0-bottom20-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia2.8b-Random64-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-Random64-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-Random64-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-Random64-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-Random64-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-Random64-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-GPT4-TopK64-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-GPT4-TopK64-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-GPT4-TopK64-ultra.jsonl \
#     --batch_size 64

# echo "Runing /dpo-pythia2.8b-GPT4-TopK64-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-GPT4-TopK64-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-GPT4-TopK64-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-RM-TopK64-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-RM-TopK64-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-RM-TopK64-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-RM-TopK64-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-RM-TopK64-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-RM-TopK64-AlpacaEval.jsonl \
#     --batch_size 64

# # ###########################################Pythia1.4B############################################
# echo "Runing dpo-pythia1.4b-lossdiff-bottom10-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-bottom10-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-bottom10-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-bottom10-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-bottom20-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-bottom20-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-bottom20-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-bottom20-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia1.4b-lossdiff-bottom30-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-bottom30-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-bottom30-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-bottom30-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-top5-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top5-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-top5-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-top5-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top5-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-top5-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-top10-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top10-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-top10-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-top10-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top10-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-top10-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia1.4b-lossdiff-top20-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-top20-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-top20-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top20-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-top20-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia1.4b-rm-bottom10-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-rm-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-rm-bottom10-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-rm-bottom10-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-rm-bottom10-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-rm-bottom10-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-rm-bottom20-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-rm-bottom20-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-rm-bottom20-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-rm-bottom20-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-rm-bottom30-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-rm-bottom30-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-rm-bottom30-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-rm-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-rm-bottom30-AlpacaEval.jsonl \
#     --batch_size 64




# echo "Runing dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia1.4b-Random52-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-Random52-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-Random52-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-Random52-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-Random52-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-Random52-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-GPT4-TopK52-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-GPT4-TopK52-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-GPT4-TopK52-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-GPT4-TopK52-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-GPT4-TopK52-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-GPT4-TopK52-AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-RM-TopK52-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-RM-TopK52-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-RM-TopK52-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-RM-TopK52-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-RM-TopK52-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-RM-TopK52-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia1.4b-lossdiff-top5-bottom30-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top5-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-top5-bottom30-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-top5-bottom30-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-lossdiff-top5-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-top5-bottom30-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia1.4b-infl-top5-bottom30-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-infl-top5-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-infl-top5-bottom30-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-infl-top5-bottom30-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-infl-top5-bottom30-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-infl-top5-bottom30-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia1.4b-infl-top5-bottom30-rm-bottom20-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-infl-top5-bottom30-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-infl-top5-bottom30-rm-bottom20-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-infl-top5-bottom30-rm-bottom20-AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-infl-top5-bottom30-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-infl-top5-bottom30-rm-bottom200-AlpacaEval.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia410m-lossdiff-top10-bottom10-rm-bottom30-ultra-goldenhh10k_ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/OOD_val/dpo-pythia410m-lossdiff-top10-bottom10-rm-top0-bottom30-ultra-goldenhh10k
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-lossdiff-top10-bottom10-rm-bottom30-ultra-goldenhh10k_ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-lossdiff-top10-bottom10-rm-bottom30-ultra-goldenhh10k_AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/OOD_val/dpo-pythia410m-lossdiff-top10-bottom10-rm-top0-bottom30-ultra-goldenhh10k
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-lossdiff-top10-bottom10-rm-bottom30-ultra-goldenhh10k_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-lossdiff-top10-bottom10-rm-bottom30-ultra-goldenhh10k_Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/OOD_val/dpo-pythia410m-lossdiff-top10-bottom10-rm-top0-bottom30-ultra-goldenhh10k
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-lossdiff-top10-bottom10-rm-bottom30-ultra-goldenhh10k_Vicuna.jsonl \
#     --batch_size 64


# echo "Runing dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra-goldenhh10k_ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/OOD_val/dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra-goldenhh10k
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra-goldenhh10k_ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra-goldenhh10k_AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/OOD_val/dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra-goldenhh10k
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra-goldenhh10k_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra-goldenhh10k_Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/OOD_val/dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra-goldenhh10k
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra-goldenhh10k_Vicuna.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra-goldenhh10k_ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/OOD_val/dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra-goldenhh10k
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra-goldenhh10k_ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-top0-bottom20-rm-bottom20-ultra-goldenhh10k_AlpacaEval"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/OOD_val/dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra-goldenhh10k
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra-goldenhh10k_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra-goldenhh10k_Vicuna"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/OOD_val/dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra-goldenhh10k
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20-ultra-goldenhh10k_Vicuna.jsonl \
#     --batch_size 64



# echo "Runing slic-pythia1.4b-ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-ultra-beta0.1
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b_AlpacaEval"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-ultra-beta0.1
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b_Vicuna"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-ultra-beta0.1
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_slic-pythia1.4b_Vicuna.jsonl \
#     --batch_size 64



# echo "Runing slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20_AlpacaEval"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20_Vicuna"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20-ultra
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20_Vicuna.jsonl \
#     --batch_size 64


























# echo "Runing dpo-pythia410m-val-ultra-1epoch_ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-val-ultra-1epoch
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-val-ultra-1epoch_ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-val-ultra-1epoch_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-val-ultra-1epoch_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-val-ultra-1epoch_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-val-ultra-1epoch_Vicuna.jsonl \
#     --batch_size 64


# echo "Runing slic-pythia1.4b-val-ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-val-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-val-ultra_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-val-ultra_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-val-ultra_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-val-ultra_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_slic-pythia1.4b-val-ultra_Vicuna.jsonl \
#     --batch_size 64




# echo "Runing dpo-pythia2.8b-val-ultra_ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-val-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-val-ultra_ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-val-ultra_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-val-ultra_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-val-ultra_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_dpo-pythia2.8b-val-ultra_Vicuna.jsonl \
#     --batch_size 64



# echo "Runing slic-pythia410m-val-ultra_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-val-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-val-ultra_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-val-ultra_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-val-ultra_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-val-ultra_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_slic-pythia410m-val-ultra_Vicuna.jsonl \
#     --batch_size 64





# echo "Runing slic-pythia410m-val-ultra_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-val-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-val-ultra_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-val-ultra_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-val-ultra_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-val-ultra_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_slic-pythia410m-val-ultra_Vicuna.jsonl \
#     --batch_size 64




# echo "Runing dpo-pythia410m-original_train-ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia410m-original_train-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-original_train-ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-original_train_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_dpo-pythia410m-original_train_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia410m-original_train_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_dpo-pythia410m-original_train_Vicuna.jsonl \
#     --batch_size 64



# echo "Runing dpo-pythia1.4b-original_train_ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia1.4b-original_train-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-original_train_ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-original_train_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_dpo-pythia1.4b-original_train_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia1.4b-original_train_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_dpo-pythia1.4b-original_train_Vicuna.jsonl \
#     --batch_size 64





# echo "Runing dpo-pythia2.8b-original_train_ultra"
# model_path=/root/autodl-tmp/influence/dpo_ckpts/dpo-pythia2.8b-original_train-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-original_train_ultra.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-original_train_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_dpo-pythia2.8b-original_train_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing dpo-pythia2.8b-original_train_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_dpo-pythia2.8b-original_train_Vicuna.jsonl \
#     --batch_size 64



# echo "Runing slic-pythia1.4b-original_train_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia1.4b-original_train-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-original_train_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-original_train_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/generate_by_slic-pythia1.4b-original_train_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia1.4b-original_train_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia1.4b/vicuna/generate_by_slic-pythia1.4b-original_train_Vicuna.jsonl \
#     --batch_size 64



# echo "Runing slic-pythia410m-original_train_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia410m-original_train-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-original_train_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-original_train_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/generate_by_slic-pythia410m-original_train_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia410m-original_train_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia410m/vicuna/generate_by_slic-pythia410m-original_train_Vicuna.jsonl \
#     --batch_size 64


# echo "Runing slic-pythia2.8b-original_train_ultra"
# model_path=/root/autodl-tmp/influence/slic_ckpts/slic-pythia2.8b-original_train-ultra
# input_path=/root/autodl-tmp/influence/dataset/ultrafeedback/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-original_train_ultra.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia2.8b-original_train_AlpacaEval"
# input_path=/root/autodl-tmp/influence/dataset/AlpacaEval/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/generate_by_slic-pythia2.8b-original_train_AlpacaEval.jsonl \
#     --batch_size 64

# echo "Runing slic-pythia2.8b-original_train_Vicuna"
# input_path=/root/autodl-tmp/influence/dataset/vicuna_bench/test.jsonl
# python vllm_generate/vllm_infer.py \
#     --model_path $model_path \
#     --tokenizer_path $model_path \
#     --input_path $input_path \
#     --output_path /root/autodl-tmp/influence/model_generate/pythia2.8b/vicuna/generate_by_slic-pythia2.8b-original_train_Vicuna.jsonl \
#     --batch_size 64


