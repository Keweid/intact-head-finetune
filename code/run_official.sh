#!/bin/sh
# 用法: run_official.sh <标签> <检查点目录名> <评测种子> [额外的 hydra 覆盖...]
# 环境变量: TASK (默认 pusht), SOLVER 与 MODE (默认 direct；带搜索时为 guarded_a)
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
TAG=$1; CKPT=$2; SEED=$3; shift 3
OUT=$STUDY_DATA/runs/$TAG
mkdir -p "$OUT" && cd "$OUT" || exit 1
export STABLEWM_HOME=$STUDY_DATA
export INTACT_TRACE=$OUT/trace_s$SEED.npz
# 先删掉同名的旧轨迹，避免本次失败时误用上一次的结果；并把影响评测的开关写进日志。
rm -f "$INTACT_TRACE"
SWITCHES="TASK=${TASK:-pusht} SOLVER=${SOLVER:-direct} MODE=${MODE:-direct} INTACT_ALIGN=${INTACT_ALIGN:-} INTACT_RENDER_FIX=${INTACT_RENDER_FIX:-} INTACT_SWAP_FROM=${INTACT_SWAP_FROM:-} INTACT_SWAP_DIMS=${INTACT_SWAP_DIMS:-} CKPT=$CKPT"
"$PY" -B "$S/mac_eval.py" --config-name=${TASK:-pusht} solver=${SOLVER:-direct} \
  policy=$CKPT/weights_epoch_1.pt seed=$SEED eval.num_eval=100 eval.protocol=official \
  eval.inference_mode=${MODE:-direct} cache_dir=$STUDY_DATA sdpa_backend=math \
  output.filename=runs/$TAG/${TASK:-pusht}_${MODE:-direct}_s${SEED}.txt hydra.run.dir=$OUT/hydra_s$SEED "$@" > "$OUT/s$SEED.log" 2>&1
RC=$?
echo "[run_official] $SWITCHES exit=$RC" >> "$OUT/s$SEED.log"
[ $RC -eq 0 ] || rm -f "$INTACT_TRACE"
echo "$TAG eval-seed $SEED exit=$RC $(grep -o "'success_rate': [0-9.]*" "$OUT/s$SEED.log")"
[ $RC -eq 0 ]
