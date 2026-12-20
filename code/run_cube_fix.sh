#!/bin/sh
# 用法: run_cube_fix.sh <名称> <评测种子列表，用引号括起> <finetune.py 的损失权重参数...>
# Cube 补救方案：按给定损失权重微调动作头（留出开发与评测种子），再在给定的评测种子上评测。
# 例: run_cube_fix.sh cubefix_roll "100 101" --w_native 1 --w_roll 1 --w_plan 1
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
NAME=$1; SEEDS=$2; shift 2
unset SOLVER MODE INTACT_ALIGN INTACT_RENDER_FIX
export TASK=cube
cd $STUDY_DATA || exit 1
step() {
  LOG=$1; shift
  "$@" > "$LOG.raw" 2>&1; RC=$?
  grep -v -E "objc\[|INFO" "$LOG.raw" > "$LOG"; rm -f "$LOG.raw"
  [ $RC -eq 0 ] || { echo "步骤失败 exit=$RC: $LOG"; exit 1; }
}
if [ ! -e "$STUDY_DATA/checkpoints/${NAME}_u2000" ]; then
  step "$STUDY_DATA/runs/ft_logs/$NAME.log" "$PY" -u -B "$S/finetune.py" --name $NAME --base intact_goal_cube_s0_p77_v1 \
    --dataset ogbench/cube_single_expert --updates 2000 "$@" \
    --holdout_seeds 0 1 42 100 101 102 103 104 105 106 107 108 109 200 201 202 203 204 205 206 207 208 209
  echo "$NAME 微调完成 $(date +%H:%M)"
fi
for s in $SEEDS; do
  "$S/run_official.sh" $NAME ${NAME}_u2000 $s || exit 1
done
