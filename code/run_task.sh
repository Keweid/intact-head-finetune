#!/bin/sh
# 用法: run_task.sh <任务名 tworoom|reacher|cube> <数据集名> <官方训练种子>
# 缓存潜变量，按固定设置微调动作头，在评测种子 200-209 上评测微调后的模型。
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
TASK=$1; DATASET=$2; SEED=$3
export TASK
BASE=intact_goal_${TASK}_s${SEED}_p77_v1
cd $STUDY_DATA || exit 1
# 运行一个 Python 步骤：完整输出先落盘，再滤掉无关行；步骤失败就中止，避免后面评测到同名的旧检查点。
step() {
  LOG=$1; shift
  "$@" > "$LOG.raw" 2>&1; RC=$?
  grep -v -E "objc\[|INFO" "$LOG.raw" > "$LOG"; rm -f "$LOG.raw"
  [ $RC -eq 0 ] || { echo "步骤失败 exit=$RC: $LOG"; exit 1; }
}
step "$STUDY_DATA/runs/ft_logs/cache_${TASK}_s$SEED.log" "$PY" -u -B "$S/cache_latents.py" $BASE $DATASET
step "$STUDY_DATA/runs/ft_logs/ft_${TASK}_s$SEED.log" "$PY" -u -B "$S/finetune.py" --name ft_${TASK}_s$SEED --base $BASE --dataset $DATASET --updates 2000 --w_native 1 --w_plan 1 \
  --holdout_seeds 0 1 42 200 201 202 203 204 205 206 207 208 209
for s in 200 201 202 203 204 205 206 207 208 209; do
  "$S/run_official.sh" ${TASK}_ft_s$SEED ft_${TASK}_s${SEED}_u2000 $s
done
