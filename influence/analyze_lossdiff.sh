

# python influence/analyze_loss_diff.py \
#     --input_file storage/dataset/ultrafeedback/train.jsonl \
#     --output_file storage/lossdiff/Qwen3-8B-Base/lossDiff.jsonl \
#     --train_model_path storage/dpo_ckpts/Qwen3-8B-Base_fulldata_lr2e-4 \
#     --val_model_path storage/dpo_ckpts/Qwen3-8B-Base_ultra_val \
#     --ref_model_path storage/sft_outputs/sft_Qwen3-8B-Base_ultra200k_merged \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 1 \
#     --plot --use_lora

# python influence/analyze_loss_diff.py \
#     --input_file storage/dataset/ultrafeedback/train.jsonl \
#     --output_file storage/lossdiff/Qwen3-8B-Base/lossDiff_val_noise0.1.jsonl \
#     --train_model_path storage/dpo_ckpts/Qwen3-8B-Base_fulldata_lr2e-4 \
#     --val_model_path storage/dpo_ckpts/Qwen3-8B-Base_ultra_val_noise0.1 \
#     --ref_model_path storage/sft_outputs/sft_Qwen3-8B-Base_ultra200k_merged \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 1 \
#     --plot --use_lora

# python influence/analyze_loss_diff.py \
#     --input_file storage/dataset/ultrafeedback/train.jsonl \
#     --output_file storage/lossdiff/Qwen3-8B-Base/lossDiff_val_noise0.2.jsonl \
#     --train_model_path storage/dpo_ckpts/Qwen3-8B-Base_fulldata_lr2e-4 \
#     --val_model_path storage/dpo_ckpts/Qwen3-8B-Base_ultra_val_noise0.2 \
#     --ref_model_path storage/sft_outputs/sft_Qwen3-8B-Base_ultra200k_merged \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 1 \
#     --plot --use_lora

# python influence/analyze_loss_diff.py \
#     --input_file storage/dataset/ultrafeedback/train.jsonl \
#     --output_file storage/lossdiff/Qwen3-8B-Base/lossDiff_val_noise0.3.jsonl \
#     --train_model_path storage/dpo_ckpts/Qwen3-8B-Base_fulldata_lr2e-4 \
#     --val_model_path storage/dpo_ckpts/Qwen3-8B-Base_ultra_val_noise0.3 \
#     --ref_model_path storage/sft_outputs/sft_Qwen3-8B-Base_ultra200k_merged \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 1 \
#     --plot --use_lora

# python influence/analyze_loss_diff.py \
#     --input_file storage/dataset/ultrafeedback/train.jsonl \
#     --output_file storage/lossdiff/Qwen3-8B-Base/lossDiff_val_noise0.4.jsonl \
#     --train_model_path storage/dpo_ckpts/Qwen3-8B-Base_fulldata_lr2e-4 \
#     --val_model_path storage/dpo_ckpts/Qwen3-8B-Base_ultra_val_noise0.4 \
#     --ref_model_path storage/sft_outputs/sft_Qwen3-8B-Base_ultra200k_merged \
#     --beta 0.1 \
#     --max_prompt_length 200 \
#     --max_completion_length 400 \
#     --batch_size 1 \
#     --plot --use_lora



python influence/analyze_loss_diff.py \
    --input_file storage/dataset/ultrafeedback/train.jsonl \
    --output_file storage/lossdiff/Llama-3.1-8B/lossDiff.jsonl \
    --train_model_path storage/dpo_ckpts/Llama-3.1-8B_ultra_fulldata_lr2e-4 \
    --val_model_path storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val \
    --ref_model_path storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged \
    --beta 0.1 \
    --max_prompt_length 200 \
    --max_completion_length 400 \
    --batch_size 1 \
    --plot --use_lora


python influence/analyze_loss_diff.py \
    --input_file storage/dataset/ultrafeedback/train.jsonl \
    --output_file storage/lossdiff/Llama-3.1-8B/lossDiff_val_noise0.1.jsonl \
    --train_model_path storage/dpo_ckpts/Llama-3.1-8B_ultra_fulldata_lr2e-4 \
    --val_model_path storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val-noise0.1 \
    --ref_model_path storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged \
    --beta 0.1 \
    --max_prompt_length 200 \
    --max_completion_length 400 \
    --batch_size 1 \
    --plot --use_lora

python influence/analyze_loss_diff.py \
    --input_file storage/dataset/ultrafeedback/train.jsonl \
    --output_file storage/lossdiff/Llama-3.1-8B/lossDiff_val_noise0.2.jsonl \
    --train_model_path storage/dpo_ckpts/Llama-3.1-8B_ultra_fulldata_lr2e-4 \
    --val_model_path storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val-noise0.2 \
    --ref_model_path storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged \
    --beta 0.1 \
    --max_prompt_length 200 \
    --max_completion_length 400 \
    --batch_size 1 \
    --plot --use_lora

python influence/analyze_loss_diff.py \
    --input_file storage/dataset/ultrafeedback/train.jsonl \
    --output_file storage/lossdiff/Llama-3.1-8B/lossDiff_val_noise0.3.jsonl \
    --train_model_path storage/dpo_ckpts/Llama-3.1-8B_ultra_fulldata_lr2e-4 \
    --val_model_path storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val-noise0.3 \
    --ref_model_path storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged \
    --beta 0.1 \
    --max_prompt_length 200 \
    --max_completion_length 400 \
    --batch_size 1 \
    --plot --use_lora

python influence/analyze_loss_diff.py \
    --input_file storage/dataset/ultrafeedback/train.jsonl \
    --output_file storage/lossdiff/Llama-3.1-8B/lossDiff_val_noise0.4.jsonl \
    --train_model_path storage/dpo_ckpts/Llama-3.1-8B_ultra_fulldata_lr2e-4 \
    --val_model_path storage/dpo_ckpts/dpo-llama3.1-8b_ultra-val-noise0.4 \
    --ref_model_path storage/sft_outputs/sft_Llama-3.1-8B_ultra200k_merged \
    --beta 0.1 \
    --max_prompt_length 200 \
    --max_completion_length 400 \
    --batch_size 1 \
    --plot --use_lora