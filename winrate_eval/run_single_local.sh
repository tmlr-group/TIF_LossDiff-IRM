#!/usr/bin/env bash
# single_score_eval.sh
set -euo pipefail

##############################
# 1. 数据集 & 文件配置
##############################
ULTRA_POLICY_FILES=(
    # model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B_ultra.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B-noInst-ultra.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noIns_ultra-lr2e-4-ultra.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-rm-bottom20-ultra.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-lossdiff-bottom20-ultra.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-lossdiff-bottom20-rm-bottom20-ultra.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-CurriDPO-topK64-ultra.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noise0.4-lossdiff-bottom20-rm-bottom20-ultra.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noise0.1-lossdiff-bottom20-rm-bottom20-ultra.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noise0.2-lossdiff-bottom20-rm-bottom20-ultra.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noise0.3-lossdiff-bottom20-rm-bottom20-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr2e-4-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr5e-6-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_Random64-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_GPT4-top64-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_RM1.4b-top64-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriGPT4_lr2e-4-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriRM1.4B_lr2e-4-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top10-bottom10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10_rm-bottom20-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-bottom20-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_dropdata_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_valnoise0.1_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_valnoise0.2_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_valnoise0.3_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_valnoise0.4_lossdiff-top10-bottom10_rm-top10-bottom10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_dropdata_lossdiff-bottom10-top10_rm-bottom10-top10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_train_val-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-noise0.1-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-noise0.2-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-noise0.3-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-noise0.4-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_train_val-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_ultra_val-ultra.jsonl
    # ####################
    # model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_ultra.jsonl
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
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_ultra_fulldata_lr2e-4-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_Random64-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_GPT_Top64-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_RM1.4b_Top64-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_lossdiff-bottom10-top10_rm-bottom10-top10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_lossdiff-bottom10-top10-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_rm-bottom10-top10-ultra.jsonl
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
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_armMAP-top64-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_armMAP-Mid64-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_armMAP-Mid64-ultra.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-ultra.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-ultra.jsonl
    model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-centered-ultra.jsonl
    model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-centered-ultra.jsonl
)

ALPACA_POLICY_FILES=(
    # model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B_AlpacaEval.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B-noInst-Alpaca.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noIns_ultra-lr2e-4-Alpaca.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-rm-bottom20-Alpaca.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-lossdiff-bottom20-Alpaca.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-lossdiff-bottom20-rm-bottom20-Alpaca.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-CurriDPO-topK64-Alpaca.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noise0.4-lossdiff-bottom20-rm-bottom20-Alpaca.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noise0.1-lossdiff-bottom20-rm-bottom20-Alpaca.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noise0.2-lossdiff-bottom20-rm-bottom20-Alpaca.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noise0.3-lossdiff-bottom20-rm-bottom20-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr2e-4-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr5e-6-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_Random64-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_GPT4-top64-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_RM1.4b-top64-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriGPT4_lr2e-4-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriRM1.4B_lr2e-4-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10_rm-bottom20-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-bottom20-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_dropdata_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_valnoise0.1_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_valnoise0.2_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_valnoise0.3_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_valnoise0.4_lossdiff-top10-bottom10_rm-top10-bottom10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_dropdata_lossdiff-bottom10-top10_rm-bottom10-top10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_train_val-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-noise0.1-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-noise0.2-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-noise0.3-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-noise0.4-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_train_val-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_ultra_val-Alpaca.jsonl
    # ####################
    # model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_AlpacaEval.jsonl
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
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_ultra_fulldata_lr2e-4-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_Random64-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_GPT_Top64-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_RM1.4b_Top64-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_lossdiff-bottom10-top10_rm-bottom10-top10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_lossdiff-bottom10-top10-Alpaca.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_rm-bottom10-top10-Alpaca.jsonl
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
    model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-centered-Alpaca.jsonl
    model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-centered-Alpaca.jsonl

)

VICUNA_POLICY_FILES=(
    # model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B_Vicuna.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B-noInst-Vicuna.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noIns_ultra-lr2e-4-Vicuna.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-rm-bottom20-Vicuna.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-lossdiff-bottom20-Vicuna.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-lossdiff-bottom20-rm-bottom20-Vicuna.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-CurriDPO-topK64-Vicuna.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noise0.4-lossdiff-bottom20-rm-bottom20-Vicuna.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noise0.1-lossdiff-bottom20-rm-bottom20-Vicuna.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noise0.2-lossdiff-bottom20-rm-bottom20-Vicuna.jsonl
    # storage/model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b-noise0.3-lossdiff-bottom20-rm-bottom20-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr2e-4-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_fulldata_lr5e-6-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_Random64-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_GPT4-top64-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_RM1.4b-top64-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriGPT4_lr2e-4-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_ultra_curriRM1.4B_lr2e-4-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_lossdiff-top10-bottom10_rm-bottom20-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_rm-bottom20-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_dropdata_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_valnoise0.1_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_valnoise0.2_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_valnoise0.3_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_valnoise0.4_lossdiff-top10-bottom10_rm-top10-bottom10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_dropdata_lossdiff-bottom10-top10_rm-bottom10-top10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_train_val-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-noise0.1-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-noise0.2-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-noise0.3-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_dpo-llama3.1-8b_ultra-val-noise0.4-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_train_val-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_ultra_val-Vicuna.jsonl
    # ####################
    # model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_Vicuna.jsonl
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
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_ultra_fulldata_lr2e-4-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_Random64-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_GPT_Top64-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_RM1.4b_Top64-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_lossdiff-bottom10-top10_rm-bottom10-top10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_lossdiff-bottom10-top10-Vicuna.jsonl
    # model_generate/Llama-3.1-8B/generate_by_slic_Llama-3.1-8B_rm-bottom10-top10-Vicuna.jsonl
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
    model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-centered-Vicuna.jsonl
    model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-centered-Vicuna.jsonl
)

ARENA_HARD_POLICY_FILES=(
    # model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B_ArenaHardv0.1.jsonl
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
    # model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_ArenaHardv0.1.jsonl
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

    # model_generate/Pythia410M/generate_by_sft-pythia410m_ArenaHardv0.1.jsonl
    # model_generate/Pythia1.4B/generate_by_sft-pythia1.4b_ArenaHardv0.1.jsonl
    # model_generate/Pythia2.8B/generate_by_sft-pythia2.8b_ArenaHardv0.1.jsonl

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

    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_armMAP-top64-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_armMAP-top64-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_armMAP-Mid64-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_armMAP-Mid64-ArenaHardv0.1.jsonl
    # model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-ArenaHardv0.1.jsonl
    # model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-ArenaHardv0.1.jsonl
    model_generate/Llama-3.1-8B/generate_by_Llama-3.1-8B_absIRM-Mid80-centered-ArenaHardv0.1.jsonl
    model_generate/Qwen3-8B-Base/generate_by_Qwen3-8B-Base_absIRM-Mid80-centered-ArenaHardv0.1.jsonl
)

# 注意：single-score 只需一条 response，不需要 ref；这里直接复用 policy 本身即可
# 如果后续想换“golden ref”，把下面变量改掉即可
ULTRA_REF_FILE="storage/model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B-noInst-ultra.jsonl"
ALPACA_REF_FILE="storage/model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B-noInst-Alpaca.jsonl"
VICUNA_REF_FILE="storage/model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B-noInst-Vicuna.jsonl"
ARENA_HARD_REF_FILE="model_generate/Llama-3.1-8B/generate_by_sft_Llama-3.1-8B_ArenaHardv0.1.jsonl"

# ULTRA_REF_FILE=model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_ultra.jsonl
# ALPACA_REF_FILE=model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_AlpacaEval.jsonl
# VICUNA_REF_FILE=model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_Vicuna.jsonl
# ARENA_HARD_REF_FILE=model_generate/Qwen3-8B-Base/generate_by_sft_Qwen3-8B-Base_ArenaHardv0.1.jsonl


##############################
# 2. 运行超参
##############################
EVAL_SCRIPT="winrate_eval/single_score_local.py"   # 你本地的 single-score 脚本
GREEN='\033[0;32m'; RED='\033[0;31m'; NC='\033[0m'
BENCHMARKS=(ULTRA ALPACA VICUNA ARENA_HARD)
# BENCHMARKS=(ARENA_HARD)
N_REPEAT=1              # 对同一 temperature 跑几次
SEEDS=(47)              # 每次跑的随机种子
# temperatures=(0.1 0.2)
temperatures=(0.0)


##############################
# 4. 主循环
##############################
for BENCH in "${BENCHMARKS[@]}"; do
    POLICY_ARRAY="${BENCH}_POLICY_FILES[@]"
    # REF_VAR="${BENCH}_REF_FILE"

    for POLICY_FILE in "${!POLICY_ARRAY}"; do
        [[ ! -f "$POLICY_FILE" ]] && echo -e "${RED}Skip: $POLICY_FILE${NC}" && continue
        # [[ ! -f "${!REF_VAR}" ]]  && echo -e "${RED}Skip ref: ${!REF_VAR}${NC}" && continue

        # 构造输出目录
        OUT_BASE="${POLICY_FILE/model_generate/single_score_result}"
        OUT_BASE="${OUT_BASE/generate_by_dpo-/single_by_}"
        OUT_BASE="${OUT_BASE%.jsonl}"
        mkdir -p "$(dirname "$OUT_BASE")"

        # 对每个 temperature 跑
        for temp in "${temperatures[@]}"; do
            scores=()           # 存放该 temperature 下所有重复跑的分数

            for ((rep=1; rep<=N_REPEAT; rep++)); do
                seed=${SEEDS[$((rep-1))]}          # 按顺序取 seed
                OUT_FILE="${OUT_BASE}_t${temp}_s${seed}.jsonl"
                [[ -f "$OUT_FILE" ]] && echo -e "${GREEN}Skip t=$temp s=$seed: $OUT_FILE${NC}" && continue

                echo -e "${GREEN}Run t=$temp s=$seed: $POLICY_FILE${NC}"
                python "$EVAL_SCRIPT" \
                    --policy_file   "$POLICY_FILE" \
                    --output_path   "$OUT_FILE" \
                    --batch_size    512 \
                    --seed          "$seed" \
                    --tensor_parallel_size 2 \
                    --temperature   "$temp" \
                    --model_path "../../../LLMs/Qwen3-32B" \
                    --tokenizer_path "../../../LLMs/Qwen3-32B"

                # 提取平均分
                SUM_TXT="${OUT_FILE%.jsonl}_summary.txt"
                avg_score=$(grep -Po 'Average valid score.*\K\d+\.\d+' "$SUM_TXT")
                scores+=("$avg_score")
            done
        done
    done
done