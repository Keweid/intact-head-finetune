#!/bin/sh
# 用法: run_ftseed.sh <官方训练种子> <微调种子...>
# 在一个 PushT 官方底座上，按确认性检验的固定设置换微调随机种子重复微调，每次都在同样的 1,300 局上评测。
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
B=$1; shift
BASE=intact_goal_pusht_s${B}_p77_v1
unset TASK SOLVER MODE INTACT_ALIGN INTACT_RENDER_FIX
cd $STUDY_DATA || exit 1
# 运行一个 Python 步骤：完整输出先落盘，再滤掉无关行；步骤失败就中止，避免后面评测到同名的旧检查点。
step() {
  LOG=$1; shift
  "$@" > "$LOG.raw" 2>&1; RC=$?
  grep -v -E "objc\[|INFO" "$LOG.raw" > "$LOG"; rm -f "$LOG.raw"
  [ $RC -eq 0 ] || { echo "步骤失败 exit=$RC: $LOG"; exit 1; }
}
for R in "$@"; do
  NAME=ft_s${B}_r$R
  [ -e "$STUDY_DATA/checkpoints/${NAME}_u2000" ] && { echo "已存在 ${NAME}_u2000，拒绝覆盖"; exit 1; }
  step "$STUDY_DATA/runs/ft_logs/$NAME.log" "$PY" -u -B "$S/finetune.py" --name $NAME --base $BASE --seed $R --updates 2000 --w_native 1 --w_plan 1 \
    --holdout_seeds 0 1 42 100 101 102 103 104 105 106 107 108 109 200 201 202 203 204 205 206 207 208 209
  echo "$NAME 微调完成 $(date +%H:%M)"
  for s in 200 201 202 203 204 205 206 207 208 209 0 1 42; do
    "$S/run_official.sh" $NAME ${NAME}_u2000 $s || exit 1
  done
done
