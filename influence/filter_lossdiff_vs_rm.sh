python influence/filter_lossdiff_vs_rm_v1.py \
    --input_path storage/lossdiff/Qwen3-8B-Base/slic_lossDiff.jsonl \
    --output_path storage/slic_lossdiff_select/ultrafeedback/Qwen3-8B-Base/select \
    --save_dropped_path storage/slic_lossdiff_select/ultrafeedback/Qwen3-8B-Base/drop \
    --drop_top_delta_percent 10 \
    --drop_bottom_delta_percent 10 \
    --drop_top_reward_percent 10 \
    --drop_bottom_reward_percent 10 --plot

python influence/filter_lossdiff_vs_rm_v1.py \
    --input_path storage/lossdiff/Qwen3-8B-Base/slic_lossDiff.jsonl \
    --output_path storage/slic_lossdiff_select/ultrafeedback/Qwen3-8B-Base/select \
    --save_dropped_path storage/slic_lossdiff_select/ultrafeedback/Qwen3-8B-Base/drop \
    --drop_top_delta_percent 10 \
    --drop_bottom_delta_percent 10 \
    --drop_top_reward_percent 0 \
    --drop_bottom_reward_percent 0 --plot

python influence/filter_lossdiff_vs_rm_v1.py \
    --input_path storage/lossdiff/Qwen3-8B-Base/slic_lossDiff.jsonl \
    --output_path storage/slic_lossdiff_select/ultrafeedback/Qwen3-8B-Base/select \
    --save_dropped_path storage/slic_lossdiff_select/ultrafeedback/Qwen3-8B-Base/drop \
    --drop_top_delta_percent 0 \
    --drop_bottom_delta_percent 0 \
    --drop_top_reward_percent 10 \
    --drop_bottom_reward_percent 10 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Qwen3-8B-Base/lossDiff.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/select \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/drop \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 10 \
#     --drop_bottom_reward_percent 10 --plot


# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Qwen3-8B-Base/lossDiff.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/select \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/drop \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 0 --plot


# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Qwen3-8B-Base/lossDiff.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/select \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/drop \
#     --drop_top_delta_percent 0 \
#     --drop_bottom_delta_percent 0 \
#     --drop_top_reward_percent 10 \
#     --drop_bottom_reward_percent 10 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Qwen3-8B-Base/lossDiff.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/select \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/drop \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 20 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Qwen3-8B-Base/lossDiff.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/select \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/drop \
#     --drop_top_delta_percent 0 \
#     --drop_bottom_delta_percent 0 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 20 --plot


# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Qwen3-8B-Base/lossDiff_val_noise0.1.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/select_val_noise0.1 \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/drop_val_noise0.1 \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 10 \
#     --drop_bottom_reward_percent 10 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Qwen3-8B-Base/lossDiff_val_noise0.2.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/select_val_noise0.2 \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/drop_val_noise0.2 \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 10 \
#     --drop_bottom_reward_percent 10 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Qwen3-8B-Base/lossDiff_val_noise0.3.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/select_val_noise0.3 \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/drop_val_noise0.3 \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 10 \
#     --drop_bottom_reward_percent 10 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Qwen3-8B-Base/lossDiff_val_noise0.4.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/select_val_noise0.4 \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Qwen3-8B-Base/drop_val_noise0.4 \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 10 \
#     --drop_bottom_reward_percent 10 --plot


# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Llama-3.1-8B/lossDiff.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/select \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/drop \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 10 \
#     --drop_bottom_reward_percent 10 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Llama-3.1-8B/lossDiff.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/select \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/drop \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 0 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Llama-3.1-8B/lossDiff.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/select \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/drop \
#     --drop_top_delta_percent 0 \
#     --drop_bottom_delta_percent 0 \
#     --drop_top_reward_percent 10 \
#     --drop_bottom_reward_percent 10 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Llama-3.1-8B/lossDiff.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/select \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/drop \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 20 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Llama-3.1-8B/lossDiff.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/select \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/drop \
#     --drop_top_delta_percent 0 \
#     --drop_bottom_delta_percent 0 \
#     --drop_top_reward_percent 0 \
#     --drop_bottom_reward_percent 20 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Llama-3.1-8B/lossDiff_val_noise0.1.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/select_val_noise0.1 \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/drop_val_noise0.1 \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 10 \
#     --drop_bottom_reward_percent 10 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Llama-3.1-8B/lossDiff_val_noise0.2.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/select_val_noise0.2 \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/drop_val_noise0.2 \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 10 \
#     --drop_bottom_reward_percent 10 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Llama-3.1-8B/lossDiff_val_noise0.3.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/select_val_noise0.3 \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/drop_val_noise0.3 \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 10 \
#     --drop_bottom_reward_percent 10 --plot

# python influence/filter_lossdiff_vs_rm_v1.py \
#     --input_path storage/lossdiff/Llama-3.1-8B/lossDiff_val_noise0.4.jsonl \
#     --output_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/select_val_noise0.4 \
#     --save_dropped_path storage/lossdiff_select/ultrafeedback/Llama-3.1-8B/drop_val_noise0.4 \
#     --drop_top_delta_percent 10 \
#     --drop_bottom_delta_percent 10 \
#     --drop_top_reward_percent 10 \
#     --drop_bottom_reward_percent 10 --plot
