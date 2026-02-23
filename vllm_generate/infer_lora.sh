
lora_paths=(
  # storage/dpo_ckpts/Llama-3.1-8B_TIF_ultra_select0.8
  # storage/dpo_ckpts/Llama-3.1-8B_TIF_ultra_select0.6
  # storage/dpo_ckpts/Llama-3.1-8B_ultra_fulldata_lr2e-4
  # storage/dpo_ckpts/Llama-3.1-8B_ultra_fulldata_lr5e-6
  # storage/dpo_ckpts/Llama-3.1-8B_ultra_curriGPT4_lr2e-4
  # storage/dpo_ckpts/Llama-3.1-8B_ultra_curriRM1.4B_lr2e-4
  # storage/dpo_ckpts/Qwen3-8B-Base_curriGPT4_lr2e-4
  # storage/dpo_ckpts/Qwen3-8B-Base_curriRM1.4b_lr2e-4
  # storage/dpo_ckpts/Qwen3-8B-Base_fulldata_lr2e-4
  # storage/dpo_ckpts/Qwen3-8B-Base_lossdiff-top10-bottom10_rm-top10-bottom10
  # storage/dpo_ckpts/Qwen3-8B-Base_lossdiff-top10-bottom10
  # storage/dpo_ckpts/Qwen3-8B-Base_rm-top10-bottom10
  # storage/dpo_ckpts/Qwen3-8B-Base_valnoise0.1_lossdiff-top10-bottom10_rm-top10-bottom10
  # storage/dpo_ckpts/Qwen3-8B-Base_valnoise0.2_lossdiff-top10-bottom10_rm-top10-bottom10
  # storage/dpo_ckpts/Qwen3-8B-Base_valnoise0.3_lossdiff-top10-bottom10_rm-top10-bottom10
  # storage/dpo_ckpts/Qwen3-8B-Base_valnoise0.4_lossdiff-top10-bottom10_rm-top10-bottom10
  # storage/dpo_ckpts/Qwen3-8B-Base_ultra_GPT4-top64
  # storage/dpo_ckpts/Qwen3-8B-Base_ultra_RM1.4b-top64
  # storage/dpo_ckpts/Qwen3-8B-Base_ultra_Random64
  # storage/dpo_ckpts/Qwen3-8B-Base_dropdata_lossdiff-top10-bottom10_rm-top10-bottom10
  # storage/dpo_ckpts/Qwen3-8B-Base_lossdiff-top10-bottom10_rm-bottom20
  # storage/dpo_ckpts/Qwen3-8B-Base_rm-bottom20
  ############
  # storage/slic_ckpts/slic_Qwen3-8B-Base_fulldata_lr2e-4
  # storage/slic_ckpts/slic_Qwen3-8B-Base_GPT4-top64
  # storage/slic_ckpts/slic_Qwen3-8B-Base_Random64
  # storage/slic_ckpts/slic_Qwen3-8B-Base_RM1.4b-top64
  # storage/slic_ckpts/slic_Qwen3-8B-Base_lossdiff-bottom10-top10_rm-bottom10-top10
  # storage/slic_ckpts/slic_Qwen3-8B-Base_lossdiff-bottom10-top10
  # storage/slic_ckpts/slic_Qwen3-8B-Base_rm-bottom10-top10
  # storage/slic_ckpts/slic_Qwen3-8B-Base_dropdata_lossdiff-bottom10-top10_rm-bottom10-top10
  # storage/dpo_ckpts/Qwen3-8B-Base_train_val
  # storage/dpo_ckpts/Qwen3-8B-Base_ultra_val
  # storage/dpo_ckpts/Qwen3-8B-Base_ultra_val_noise0.1
  # storage/dpo_ckpts/Qwen3-8B-Base_ultra_val_noise0.2
  # storage/dpo_ckpts/Qwen3-8B-Base_ultra_val_noise0.3
  # storage/dpo_ckpts/Qwen3-8B-Base_ultra_val_noise0.4
  storage/slic_ckpts/slic_Qwen3-8B-Base_train_val
  storage/slic_ckpts/slic_Qwen3-8B-Base_ultra_val
)
# ==============================================

MODEL="Qwen3-8B-Base"
# MODEL="Llama-3.1-8B"
# model_path="cache_dir/Llama-3.1-8B"
# model_path="storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged"
model_path="storage/sft_outputs/sft_Qwen3-8B-Base_ultra200k_merged"
tokenizer_path="$model_path"

benchmarks=(
  "ultrafeedback:ultra"
  "AlpacaEval:Alpaca"
  "vicuna_bench:Vicuna"
)

for lora_path in "${lora_paths[@]}"; do
  echo "=============================="
  echo "LoRA: $lora_path"
  echo "=============================="

  for item in "${benchmarks[@]}"; do
    IFS=':' read -r dataset_key suffix <<< "$item"

    input_path="storage/dataset/${dataset_key}/test.jsonl"
    output_path="model_generate/${MODEL}/generate_by_$(basename "$lora_path")-${suffix}.jsonl"

    echo "---- Running on $dataset_key ----"
    python vllm_generate/vllm_infer_lora.py \
        --model_path      "$model_path" \
        --lora_path       "$lora_path" \
        --tokenizer_path  "$tokenizer_path" \
        --input_path      "$input_path" \
        --output_path     "$output_path" \
        --batch_size      256 \
        --tensor_parallel_size 2
  done
done

