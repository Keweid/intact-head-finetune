#!/bin/sh
# 用法: run_clear.sh <标签> <检查点目录名> <direct|guarded_a> <moderate|strict> <清单种子>
# 在 CLEAR-LeWM v0.8 的一份题目清单上评测一个检查点。结果写到 data/runs/clear/<标签>/。
# 环境变量 TASK 选任务（pusht 或 cube，默认 pusht）。检查点目录名写 random 时评测随机策略（用来核对本机环境）。
# 清单种子 0、1、42 用 CLEAR 仓库里的官方清单，其余种子用 clear_manifests.py 生成的额外清单。
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
C=${CLEAR_ROOT:-$STUDY_DATA/downloads/clear-lewm-v0.8}
TAG=$1; CKPT=$2; MODE=$3; LEVEL=$4; SEED=$5
TASK=${TASK:-pusht}
case "$SEED" in 0|1|42) MANIFEST=$C/manifests/v0.8/$TASK/$LEVEL-seed$SEED-n100.json ;; *) MANIFEST=$STUDY_DATA/clear_manifests/$TASK/$LEVEL-seed$SEED-n100.json ;; esac
[ -f "$MANIFEST" ] || { echo "没有清单 $MANIFEST"; exit 1; }
if [ "$CKPT" = random ]; then POLICY=random; else POLICY=$CKPT/weights_epoch_1.pt
  [ -f "$STUDY_DATA/checkpoints/$POLICY" ] || { echo "没有检查点 $CKPT"; exit 1; }
fi
OUT=$STUDY_DATA/runs/clear/$TAG
mkdir -p "$OUT" && cd "$OUT" || exit 1
RESULT=$OUT/$TASK-$LEVEL-seed$SEED.json
TRACE=$OUT/trace-$LEVEL-s$SEED.npz
LOG=$OUT/$LEVEL-s$SEED.log
# 先删掉同名的旧结果，避免本次失败时误用上一次的。
rm -f "$RESULT" "$TRACE"
env -u INTACT_ALIGN -u INTACT_SWAP_FROM -u INTACT_RENDER_FIX -u CLEAR_LEWM_CPU_THREADS STABLEWM_HOME=$STUDY_DATA INTACT_TRACE=$TRACE \
  "$PY" -B "$S/mac_clear_eval.py" --manifest "$MANIFEST" --policy $POLICY \
  --output "$RESULT" --mode $MODE --policy-label $TAG > "$LOG.raw" 2>&1
RC=$?
# 完整结果已经写在 JSON 里；日志只留错误信息和开关记录。
grep -v -E 'objc\[|^ |^\{|^\}|^\]' "$LOG.raw" | tail -40 > "$LOG"; rm -f "$LOG.raw"
echo "[run_clear] TASK=$TASK TAG=$TAG CKPT=$CKPT MODE=$MODE LEVEL=$LEVEL SEED=$SEED MANIFEST=$MANIFEST exit=$RC" >> "$LOG"
[ $RC -eq 0 ] || rm -f "$RESULT" "$TRACE"
SR=$([ -f "$RESULT" ] && "$PY" -I -c "import json,sys;print(json.load(open(sys.argv[1]))['metrics']['success_rate_percent'])" "$RESULT")
echo "$TAG $MODE $LEVEL seed $SEED exit=$RC SR=$SR"
[ $RC -eq 0 ]
