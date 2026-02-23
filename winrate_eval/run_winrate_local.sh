

ULTRA_POLICY_FILES=(
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr2e-4-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr5e-6-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriGPT4_lr2e-4-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriRM1.4B_lr2e-4-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_Random64-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriGPT4_lr2e-4-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriRM1.4B_lr2e-4-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top10-bottom10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_armMAP-top64-ultra.jsonl

    ####################
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_fulldata_lr2e-4-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_curriGPT4_lr2e-4-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_curriRM1.4b_lr2e-4-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top10-bottom10-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-top10-bottom10-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_GPT4-top64-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_RM1.4b-top64-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_Random64-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_valnoise0.1_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_valnoise0.2_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_valnoise0.3_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_valnoise0.4_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_dropdata_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top10-bottom10_rm-bottom20-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-bottom20-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_fulldata_lr2e-4-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_lossdiff-bottom10-top10_rm-bottom10-top10-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_lossdiff-bottom10-top10-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_rm-bottom10-top10-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_GPT4-top64-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_Random64-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_RM1.4b-top64-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_dropdata_lossdiff-bottom10-top10_rm-bottom10-top10-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_train_val-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val_noise0.1-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val_noise0.2-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val_noise0.3-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val_noise0.4-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_train_val-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_ultra_val-ultra.jsonl

    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_MAP-top64-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_MAP-top64-ultra.jsonl

    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top20-bottom20-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top30-bottom30-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top20-bottom20-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top30-bottom30-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top20-bottom20-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top30-bottom30-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-top20-bottom20-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-top30-bottom30-ultra.jsonl

    # model_generate/Llama-3.1-8B/generate_by_rsdpo_Llama-3.1-8B-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_rsdpo_Qwen3-8B-Base-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_armMAP-top64-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_armMAP-Mid64-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_armMAP-Mid64-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-centered-ultra.jsonl
    model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-centered-ultra.jsonl
)
# ULTRA_REF_FILE=model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B_ultra.jsonl
ULTRA_REF_FILE=model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_ultra.jsonl


ALPACA_POLICY_FILES=(
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr2e-4-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr5e-6-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriGPT4_lr2e-4-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriRM1.4B_lr2e-4-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_Random64-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriGPT4_lr2e-4-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriRM1.4B_lr2e-4-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top10-bottom10-Alpaca.jsonl
    ##################
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_fulldata_lr2e-4-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_curriGPT4_lr2e-4-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_curriRM1.4b_lr2e-4-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top10-bottom10-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_RM1.4b-top64-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_GPT4-top64-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_RM1.4b-top64-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_Random64-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_valnoise0.1_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_valnoise0.2_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_valnoise0.3_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_valnoise0.4_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_dropdata_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top10-bottom10_rm-bottom20-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-bottom20-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_fulldata_lr2e-4-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_lossdiff-bottom10-top10_rm-bottom10-top10-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_lossdiff-bottom10-top10-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_rm-bottom10-top10-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_GPT4-top64-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_Random64-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_RM1.4b-top64-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_dropdata_lossdiff-bottom10-top10_rm-bottom10-top10-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_train_val-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val_noise0.1-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val_noise0.2-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val_noise0.3-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val_noise0.4-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_train_val-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_ultra_val-Alpaca.jsonl

    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_MAP-top64-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_MAP-top64-Alpaca.jsonl

    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top20-bottom20-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top30-bottom30-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top20-bottom20-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top30-bottom30-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top20-bottom20-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top30-bottom30-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-top20-bottom20-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-top30-bottom30-Alpaca.jsonl

    # model_generate/Llama-3.1-8B/generate_by_rsdpo_Llama-3.1-8B-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_rsdpo_Qwen3-8B-Base-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_armMAP-top64-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_armMAP-top64-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_armMAP-Mid64-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_armMAP-Mid64-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-Alpaca.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-centered-Alpaca.jsonl
    model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-centered-Alpaca.jsonl
)
# ALPACA_REF_FILE=model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B_AlpacaEval.jsonl
ALPACA_REF_FILE=model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_AlpacaEval.jsonl

VICUNA_POLICY_FILES=(
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr2e-4-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr5e-6-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriGPT4_lr2e-4-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriRM1.4B_lr2e-4-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_Random64-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriGPT4_lr2e-4-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriRM1.4B_lr2e-4-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top10-bottom10-Vicuna.jsonl
    ###################
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_fulldata_lr2e-4-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_curriGPT4_lr2e-4-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_curriRM1.4b_lr2e-4-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top10-bottom10-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_GPT4-top64-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_RM1.4b-top64-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_Random64-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_valnoise0.1_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_valnoise0.2_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_valnoise0.3_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_valnoise0.4_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_dropdata_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top10-bottom10_rm-bottom20-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-bottom20-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_fulldata_lr2e-4-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_lossdiff-bottom10-top10_rm-bottom10-top10-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_lossdiff-bottom10-top10-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_rm-bottom10-top10-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_GPT4-top64-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_Random64-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_RM1.4b-top64-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_dropdata_lossdiff-bottom10-top10_rm-bottom10-top10-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_train_val-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val_noise0.1-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val_noise0.2-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val_noise0.3-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_val_noise0.4-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_train_val-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_ultra_val-Vicuna.jsonl

    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_MAP-top64-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_MAP-top64-Vicuna.jsonl

    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top20-bottom20-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top30-bottom30-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top20-bottom20-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top30-bottom30-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top20-bottom20-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top30-bottom30-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-top20-bottom20-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-top30-bottom30-Vicuna.jsonl

    # model_generate/Llama-3.1-8B/generate_by_rsdpo_Llama-3.1-8B-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_rsdpo_Qwen3-8B-Base-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_armMAP-top64-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_armMAP-top64-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_armMAP-Mid64-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_armMAP-Mid64-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-Vicuna.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-centered-Vicuna.jsonl
    model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-centered-Vicuna.jsonl
)
# VICUNA_REF_FILE=model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B_Vicuna.jsonl
VICUNA_REF_FILE=model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_Vicuna.jsonl

ARENA_HARD_POLICY_FILES=(
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr2e-4-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriGPT4_lr2e-4-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriRM1.4B_lr2e-4-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_Random64-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_RM1.4b-top64-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_GPT4-top64-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10_rm-top10-bottom10-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top10-bottom10-ArenaHardv0.1.jsonl
    # # SLiC
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_ultra_fulldata_lr2e-4-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_Random64-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_RM1.4b_Top64-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_GPT_Top64-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_lossdiff-bottom10-top10_rm-bottom10-top10-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_lossdiff-bottom10-top10-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_rm-bottom10-top10-ArenaHardv0.1.jsonl
    # # ####################################
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_fulldata_lr2e-4-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_curriGPT4_lr2e-4-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_curriRM1.4b_lr2e-4-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_Random64-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_GPT4-top64-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_RM1.4b-top64-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top10-bottom10_rm-top10-bottom10-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top10-bottom10-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-top10-bottom10-ArenaHardv0.1.jsonl
    # # SLiC
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_fulldata_lr2e-4-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_Random64-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_GPT4-top64-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_RM1.4b-top64-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_lossdiff-bottom10-top10_rm-bottom10-top10-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_lossdiff-bottom10-top10-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_slic_Qwen3-8B-Base_rm-bottom10-top10-ArenaHardv0.1.jsonl

    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_MAP-top64-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_ultra_MAP-top64-ArenaHardv0.1.jsonl

    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top20-bottom20-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top30-bottom30-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top20-bottom20-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top30-bottom30-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top20-bottom20-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_lossdiff-top30-bottom30-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-top20-bottom20-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_rm-top30-bottom30-ArenaHardv0.1.jsonl

    # model_generate/Llama-3.1-8B/generate_by_rsdpo_Llama-3.1-8B-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_rsdpo_Qwen3-8B-Base-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_armMAP-top64-ArenaHardv0.1.jsonl

    # model_generate/Pythia410M/generate_by_dpo_pythia410m_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo_pythia1.4b_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia1.4b-GPT4-TopK52_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia1.4b-lossdiff-top5-bottom30_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia1.4b-rm-bottom20_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia2.8b_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia2.8b-GPT4-TopK64_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia2.8b-lossdiff-bottom20_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia2.8b-lossdiff-bottom20-rm-bottom20_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia2.8b-rm-bottom20_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia410m-GPT4-TopK56_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia410m-lossdiff-top10-bottom10_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia410m-lossdiff-top10-bottom10-rm-bottom30_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia410m-Random56_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia410m-rm-bottom30_ArenaHardv0.1.jsonl

    # model_generate/Pythia410M/generate_by_slic-pythia410m_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_slic-pythia410m-GPT4-TopK56_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_slic-pythia410m-lossdiff-top10-bottom10_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_slic-pythia410m-lossdiff-top10-bottom10-rm-bottom30_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_slic-pythia410m-Random56_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_slic-pythia410m-rm-bottom30_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_slic-pythia410m-RM-TopK56_ArenaHardv0.1.jsonl

    # model_generate/Pythia410M/generate_by_slic-pythia1.4b_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_slic-pythia1.4b-lossdiff-top5-bottom30_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_slic-pythia1.4b-lossdiff-top5-bottom30-rm-bottom20_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_slic-pythia1.4b-rm-bottom20_ArenaHardv0.1.jsonl

    # model_generate/Pythia1.4B/generate_by_slic-pythia1.4b-RM-TopK52_ArenaHardv0.1.jsonl
    # model_generate/Pythia1.4B/generate_by_slic-pythia1.4b-Random52_ArenaHardv0.1.jsonl
    # model_generate/Pythia1.4B/generate_by_slic-pythia1.4b-GPT4-TopK52_ArenaHardv0.1.jsonl
    # model_generate/Pythia2.8B/generate_by_slic-pythia2.8b-lossdiff-bottom20_ArenaHardv0.1.jsonl
    # model_generate/Pythia2.8B/generate_by_slic-pythia2.8b-lossdiff-bottom20-rm-bottom20_ArenaHardv0.1.jsonl

    # model_generate/Pythia2.8B/generate_by_slic-pythia2.8b-rm-bottom20_ArenaHardv0.1.jsonl
    # model_generate/Pythia2.8B/generate_by_slic-pythia2.8b_ArenaHardv0.1.jsonl

    # model_generate/Pythia410M/generate_by_dpo-pythia1.4b-Random52_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia1.4b-RM-TopK52_ArenaHardv0.1.jsonl
    # model_generate/Pythia410M/generate_by_dpo-pythia410m-RM-TopK56_ArenaHardv0.1.jsonl
    # model_generate/Pythia2.8B/generate_by_dpo-pythia2.8b-Random64_ArenaHardv0.1.jsonl
    # model_generate/Pythia2.8B/generate_by_dpo-pythia2.8b-RM-TopK64_ArenaHardv0.1.jsonl
    # model_generate/Pythia2.8B/generate_by_slic-pythia2.8b-Random64_ArenaHardv0.1.jsonl
    # model_generate/Pythia2.8B/generate_by_slic-pythia2.8b-GPT4-TopK64_ArenaHardv0.1.jsonl
    # model_generate/Pythia2.8B/generate_by_slic-pythia2.8b-RM-TopK64_ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_armMAP-top64-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_armMAP-Mid64-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_armMAP-Mid64-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-centered-ArenaHardv0.1.jsonl
    model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-centered-ArenaHardv0.1.jsonl
)


# ARENA_HARD_REF_FILE=model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B_ArenaHardv0.1.jsonl
ARENA_HARD_REF_FILE=model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_ArenaHardv0.1.jsonl
# ARENA_HARD_REF_FILE=model_generate/Pythia410M/generate_by_sft-pythia410m_ArenaHardv0.1.jsonl
# ARENA_HARD_REF_FILE=model_generate/Pythia1.4B/generate_by_sft-pythia1.4b_ArenaHardv0.1.jsonl
# ARENA_HARD_REF_FILE=model_generate/Pythia2.8B/generate_by_sft-pythia2.8b_ArenaHardv0.1.jsonl


EVAL_SCRIPT="winrate_eval/winrate_tworound.py"
GREEN='\033[0;32m'; RED='\033[0;31m'; NC='\033[0m'
BENCHMARKS=(ULTRA ALPACA VICUNA ARENA_HARD)
# BENCHMARKS=(ARENA_HARD)
N_REPEAT=1          # 重复次数
SEEDS=(47)
# SEEDS=(47 52 36)
# temperatures=(0.0 0.1 0.2)
temperatures=(0.0)

# 工具函数：把字符串转成可计算的浮点
calc_mean_sd() {
    local arr=("$@")
    local n=${#arr[@]}

    # 用 jq 计算 sum、mean、平方差
    local json_arr=$(printf '%s\n' "${arr[@]}" | jq -R . | jq -s .)
    local mean=$(echo "$json_arr" | jq 'add/length')
    local sqsum=$(echo "$json_arr" | jq "map(. - $mean | . * .) | add")
    local sd=$(echo "$sqsum $n" | awk '{printf "%.4f", sqrt($1/$2)}')

    printf '%s\n%s\n' "$mean" "$sd"
}

for BENCH in "${BENCHMARKS[@]}"; do
    POLICY_ARRAY="${BENCH}_POLICY_FILES[@]"
    REF_VAR="${BENCH}_REF_FILE"
    for POLICY_FILE in "${!POLICY_ARRAY}"; do
        OUT_BASE="${POLICY_FILE/model_generate/winrate_result}"
        OUT_BASE="${OUT_BASE/generate_by_dpo-/winrate_by_}"
        OUT_BASE="${OUT_BASE%.jsonl}"
        
        [[ ! -f "$POLICY_FILE" ]] && echo -e "${RED}Skip: $POLICY_FILE${NC}" && continue
        [[ ! -f "${!REF_VAR}" ]]  && echo -e "${RED}Skip: ${!REF_VAR}${NC}"  && continue

        mkdir -p "$(dirname "$OUT_BASE")"

        winrates=()
        # 原：for i in $(seq 1 $N_REPEAT)
        # 改为：对 temperatures 循环
        for temp in "${temperatures[@]}"; do
            # temperature 写进文件名
            OUT_FILE="${OUT_BASE}_t${temp}.jsonl"
            [[ -f "$OUT_FILE" ]] && echo -e "${GREEN}Skip t=$temp: $OUT_FILE${NC}" && continue

            echo -e "${GREEN}Run t=$temp: $POLICY_FILE${NC}"
            python "$EVAL_SCRIPT" \
                --policy_file "$POLICY_FILE" \
                --ref_file "${!REF_VAR}" \
                --output_path "$OUT_FILE" \
                --batch_size 512 \
                --seed 47 \
                --tensor_parallel_size 2 \
                --temperature "$temp" \
                --model_path "../../../LLMs/Qwen3-32B" \
                --tokenizer_path "../../../LLMs/Qwen3-32B"

            # 提取 winrate
            SUM_TXT="${OUT_FILE%.jsonl}_summary.txt"
            winrate=$(grep -Po 'Final winrate.*\K\d+\.\d+' "$SUM_TXT")
            winrates+=("$winrate")
        done

        # （可选）统计部分与 temperature 对应，可按需修改
    done
done



