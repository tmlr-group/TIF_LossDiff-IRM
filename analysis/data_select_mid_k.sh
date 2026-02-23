
python analysis/data_select_mid_k.py \
    --input storage/influence/Qwen3-0.6B-Base_ultra_prob/step1/influence_step-1.jsonl \
    --key influence \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/IF_select60_step1.jsonl

python analysis/data_select_mid_k.py \
    --input storage/influence/Qwen3-0.6B-Base_ultra_prob/step2/influence_step-2.jsonl \
    --key influence \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/IF_select60_step2.jsonl

python analysis/data_select_mid_k.py \
    --input storage/influence/Qwen3-0.6B-Base_ultra_prob/step3/influence_step-3.jsonl \
    --key influence \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/IF_select60_step3.jsonl

python analysis/data_select_mid_k.py \
    --input storage/influence/Qwen3-0.6B-Base_ultra_prob/step4/influence_step-4.jsonl \
    --key influence \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/IF_select60_step4.jsonl

python analysis/data_select_mid_k.py \
    --input storage/influence/Qwen3-0.6B-Base_ultra_prob/step5/influence_step-5.jsonl \
    --key influence \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/IF_select60_step5.jsonl

########################################################################################

python analysis/data_select_mid_k.py \
    --input storage/influence/Llama-3.2-1B_ultra_prob/step1/influence_step-1.jsonl \
    --key influence \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/IF_select60_step1.jsonl

python analysis/data_select_mid_k.py \
    --input storage/influence/Llama-3.2-1B_ultra_prob/step2/influence_step-2.jsonl \
    --key influence \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/IF_select60_step2.jsonl

python analysis/data_select_mid_k.py \
    --input storage/influence/Llama-3.2-1B_ultra_prob/step3/influence_step-3.jsonl \
    --key influence \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/IF_select60_step3.jsonl

python analysis/data_select_mid_k.py \
    --input storage/influence/Llama-3.2-1B_ultra_prob/step4/influence_step-4.jsonl \
    --key influence \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/IF_select60_step4.jsonl

python analysis/data_select_mid_k.py \
    --input storage/influence/Llama-3.2-1B_ultra_prob/step5/influence_step-5.jsonl \
    --key influence \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/IF_select60_step5.jsonl

########################################################################################

python analysis/data_select_mid_k.py \
    --input analysis/lossdiff/Qwen3-0.6B-Base/step1/loss_diff.jsonl \
    --key delta_dpo_loss \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/lossdiff_select60_step1.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/lossdiff/Qwen3-0.6B-Base/step2/loss_diff.jsonl \
    --key delta_dpo_loss \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/lossdiff_select60_step2.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/lossdiff/Qwen3-0.6B-Base/step3/loss_diff.jsonl \
    --key delta_dpo_loss \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/lossdiff_select60_step3.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/lossdiff/Qwen3-0.6B-Base/step4/loss_diff.jsonl \
    --key delta_dpo_loss \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/lossdiff_select60_step4.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/lossdiff/Qwen3-0.6B-Base/step5/loss_diff.jsonl \
    --key delta_dpo_loss \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/lossdiff_select60_step5.jsonl

#######################################################################################

python analysis/data_select_mid_k.py \
    --input analysis/lossdiff/Llama-3.2-1B/step1/loss_diff.jsonl \
    --key delta_dpo_loss \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/lossdiff_select60_step1.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/lossdiff/Llama-3.2-1B/step2/loss_diff.jsonl \
    --key delta_dpo_loss \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/lossdiff_select60_step2.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/lossdiff/Llama-3.2-1B/step3/loss_diff.jsonl \
    --key delta_dpo_loss \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/lossdiff_select60_step3.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/lossdiff/Llama-3.2-1B/step4/loss_diff.jsonl \
    --key delta_dpo_loss \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/lossdiff_select60_step4.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/lossdiff/Llama-3.2-1B/step5/loss_diff.jsonl \
    --key delta_dpo_loss \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/lossdiff_select60_step5.jsonl

#######################################################################################

python analysis/data_select_mid_k.py \
    --input analysis/reward_margin/Qwen3-0.6B-Base/step1/reward_margin.jsonl \
    --key reward_margin \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/reward_margin_select60_step1.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/reward_margin/Qwen3-0.6B-Base/step2/reward_margin.jsonl \
    --key reward_margin \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/reward_margin_select60_step2.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/reward_margin/Qwen3-0.6B-Base/step3/reward_margin.jsonl \
    --key reward_margin \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/reward_margin_select60_step3.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/reward_margin/Qwen3-0.6B-Base/step4/reward_margin.jsonl \
    --key reward_margin \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/reward_margin_select60_step4.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/reward_margin/Qwen3-0.6B-Base/step5/reward_margin.jsonl \
    --key reward_margin \
    --keep_percent 60 \
    --output analysis/data_selection/Qwen3-0.6B-Base/reward_margin_select60_step5.jsonl

#######################################################################################

python analysis/data_select_mid_k.py \
    --input analysis/reward_margin/Llama-3.2-1B/step1/reward_margin.jsonl \
    --key reward_margin \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/reward_margin_select60_step1.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/reward_margin/Llama-3.2-1B/step2/reward_margin.jsonl \
    --key reward_margin \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/reward_margin_select60_step2.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/reward_margin/Llama-3.2-1B/step3/reward_margin.jsonl \
    --key reward_margin \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/reward_margin_select60_step3.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/reward_margin/Llama-3.2-1B/step4/reward_margin.jsonl \
    --key reward_margin \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/reward_margin_select60_step4.jsonl

python analysis/data_select_mid_k.py \
    --input analysis/reward_margin/Llama-3.2-1B/step5/reward_margin.jsonl \
    --key reward_margin \
    --keep_percent 60 \
    --output analysis/data_selection/Llama-3.2-1B/reward_margin_select60_step5.jsonl