set -euo pipefail

# CKPT_ROOT="storage/dpo_analysis/Qwen3-0.6B-Base/train-ultra_prob/checkpoint-237"
# REF_MODEL="storage/sft_outputs/sft_Qwen3-0.6B-Base_ultra200k"
# OUT_ROOT="storage/influence/Qwen3-0.6B-Base_ultra_prob"

CKPT_ROOT="storage/dpo_analysis/Llama-3.2-1B/train-ultra_prob/checkpoint-237"
REF_MODEL="storage/sft_outputs/sft_Llama-3.2-1B_ultra200k"
OUT_ROOT="storage/influence/Llama-3.2-1B_ultra_prob"


TRAIN_JSONL="storage/dataset/ultra_probing/train.jsonl"
VAL_JSONL="storage/dataset/ultra_probing/val.jsonl"

PY=${PYTHON:-python}
SCRIPT="influence/analyze_influence.py"

# 这些和你的 argparse 对齐；按需改
BETA=${BETA:-0.1}
LOSS_TYPE=${LOSS_TYPE:-sigmoid}
MAX_PROMPT=${MAX_PROMPT:-200}
MAX_COMP=${MAX_COMP:-400}
MAX_LEN=${MAX_LEN:-600}
TRUNCATION=${TRUNCATION:-keep_end}
PLOT=${PLOT:-1}

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-"expandable_segments:True"}

mkdir -p "$OUT_ROOT"
echo "[INFO] CKPT root: $CKPT_ROOT"
echo "[INFO] Steps: ${CKPT_STEPS[*]}"
echo "[INFO] Visible GPU(s): ${CUDA_VISIBLE_DEVICES:-ALL}"

ckpt="$CKPT_ROOT"
if [[ ! -d "$ckpt" ]]; then
echo "[WARN] $ckpt 不存在，跳过"
continue
fi

out_json="$OUT_ROOT/step3/influence_step-3.jsonl"
mkdir -p "$(dirname "$out_json")"

echo "[RUN] $ckpt -> $out_json"
$PY "$SCRIPT" \
    --model_path "$ckpt" \
    --ref_model_path "$REF_MODEL" \
    --train_path "$TRAIN_JSONL" \
    --val_path "$VAL_JSONL" \
    --output_path "$out_json" \
    --beta "$BETA" \
    --loss_type "$LOSS_TYPE" \
    --max_prompt_length "$MAX_PROMPT" \
    --max_completion_length "$MAX_COMP" \
    --max_length "$MAX_LEN" \
    --truncation_mode "$TRUNCATION" \
    $( [[ "$PLOT" == "1" ]] && echo --plot )







