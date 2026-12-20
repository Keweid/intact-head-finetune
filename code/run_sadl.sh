#!/bin/sh
# 用 SADL 仓库的评测规程评测一个检查点（PushT，100 局）。结果写到 data/runs/<标签>/s<种子>/。
# 用法: run_sadl.sh <标签> <检查点目录名> <direct|guarded_a> <评测种子>
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
TAG=$1; CKPT=$2; PLANNER=$3; SEED=$4
WORK=$STUDY_DATA/runs/$TAG/s$SEED
[ -f "$STUDY_DATA/checkpoints/$CKPT/weights_epoch_1.pt" ] || { echo "没有检查点 $CKPT"; exit 1; }
mkdir -p "$WORK" || exit 1
# 线程数与 SADL 的 evaluate.py 相同（各 2 个）。
env -u INTACT_ALIGN -u INTACT_SWAP_FROM -u INTACT_RENDER_FIX -u INTACT_TRACE OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 \
  "$PY" -B "$S/mac_sadl_eval.py" --checkpoint $CKPT --planner $PLANNER --seed $SEED --work "$WORK" > "$WORK/run.log.raw" 2>&1
RC=$?
grep -v -E 'objc\[' "$WORK/run.log.raw" | tail -60 > "$WORK/run.log"; rm -f "$WORK/run.log.raw"
echo "[run_sadl] TAG=$TAG CKPT=$CKPT PLANNER=$PLANNER SEED=$SEED exit=$RC" >> "$WORK/run.log"
[ $RC -eq 0 ] || rm -f "$WORK/evaluation.txt.json" "$WORK/trace.npz"
SR=$([ -f "$WORK/evaluation.txt.json" ] && "$PY" -I -c "import json,sys;r=json.load(open(sys.argv[1]));s=r['metrics']['episode_successes'];print(sum(bool(x) for x in s), '/', len(s))" "$WORK/evaluation.txt.json")
echo "$TAG $PLANNER eval-seed $SEED exit=$RC 成功 $SR"
[ $RC -eq 0 ]
