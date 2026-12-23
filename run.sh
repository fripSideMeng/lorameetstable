set -euo pipefail

: "${MODEL:?set MODEL to a local model directory}"
: "${SOURCE:?set SOURCE to t2d or sotab_full}"
: "${STRUCT_MODULES:?set STRUCT_MODULES, e.g. \"v_proj\" or \"k_proj v_proj\"}"
: "${MICRO_BS:?set MICRO_BS}"
: "${GRAD_ACCUM:?set GRAD_ACCUM}"

BUDGET=${BUDGET:-6000}
SEED=${SEED:-42}
LR=${LR:-1e-4}
EPOCHS=${EPOCHS:-3}
PRE_EPOCHS=${PRE_EPOCHS:-1}
EVAL_BS=${EVAL_BS:-8}
VAL_BS=${VAL_BS:-$EVAL_BS}
OUT_ROOT=${OUT_ROOT:-outputs}
export TABLEROLE_DATA=${TABLEROLE_DATA:-data_prepared}

case "$SOURCE" in
    t2d)        MAXLEN=${MAXLEN:-1024}; EVAL_TASKS="cta_mmtu cpa_mmtu"; GRAD_CKPT=${GRAD_CKPT:-0} ;;
    sotab_full) MAXLEN=${MAXLEN:-2048}; EVAL_TASKS="cta cpa";           GRAD_CKPT=${GRAD_CKPT:-1} ;;
    *) echo "SOURCE must be t2d or sotab_full" >&2; exit 2 ;;
esac
GC_ARGS=""
[ "$GRAD_CKPT" = 1 ] && GC_ARGS="--grad_checkpointing"

NAME=$(basename "$MODEL")_${SOURCE}_b${BUDGET}_seed${SEED}
S1="$OUT_ROOT/$NAME/stage1_struct"
S2="$OUT_ROOT/$NAME/stage2_role"
PY=${PYTHON:-python}
SRC="$(cd "$(dirname "$0")" && pwd)/tablerole"

$PY -u "$SRC/pretrain_struct.py" \
    --model "$MODEL" --out "$S1" --source "$SOURCE" --budget "$BUDGET" --drop_empty_target \
    --struct_modules $STRUCT_MODULES --table_first $GC_ARGS \
    --max_seq_len "$MAXLEN" --epochs "$PRE_EPOCHS" --lr "$LR" \
    --micro_bs "$MICRO_BS" --grad_accum "$GRAD_ACCUM" --seed "$SEED"

$PY -u "$SRC/train_role.py" \
    --model "$MODEL" --out "$S2" --source "$SOURCE" --budget "$BUDGET" --seed "$SEED" \
    --drop_empty_target --init_qkv_adapter "$S1" --table_first $GC_ARGS \
    --max_seq_len "$MAXLEN" --epochs "$EPOCHS" --lr "$LR" \
    --micro_bs "$MICRO_BS" --grad_accum "$GRAD_ACCUM" --gen_bs "$VAL_BS"

for T in $EVAL_TASKS; do
    $PY -u "$SRC/evaluate_role.py" --model "$MODEL" --adapter "$S2" --tasks "$T" \
        --gen_bs "$EVAL_BS" --out "$OUT_ROOT/$NAME/eval/${T}.json"
done
