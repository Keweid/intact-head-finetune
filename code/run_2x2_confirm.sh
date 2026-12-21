#!/bin/sh
# 用法: run_2x2_confirm.sh
# 在确认题目上补齐“展开模仿 R × 终点损失 T”的 2×2（约定见 protocol_confirm.md“第三份外部评审之后补做的两项”）。
# 新微调 N 和 N+R 两个动作头（排除的示范与 ft_fixed、ftroll_pusht 相同），各在评测种子 200-209 上评测 1,000 局。
# N+T（ft_fixed）和 N+R+T（ftroll_pusht）是已有的动作头和已有的评测，这里不重跑。
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p $STUDY_DATA/runs/ft_logs
cd $STUDY_DATA || exit 1
HOLD="0 1 42 100 101 102 103 104 105 106 107 108 109 200 201 202 203 204 205 206 207 208 209"
# 运行一个 Python 步骤：完整输出先落盘，再滤掉无关行；步骤失败就中止，避免后面评测到同名的旧检查点。
step() {
  LOG=$1; shift
  "$@" > "$LOG.raw" 2>&1; RC=$?
  grep -v -E "objc\[|INFO" "$LOG.raw" > "$LOG"; rm -f "$LOG.raw"
  [ $RC -eq 0 ] || { echo "步骤失败 exit=$RC: $LOG"; exit 1; }
}
unset INTACT_ALIGN TASK SOLVER MODE
step "$STUDY_DATA/runs/ft_logs/c2x2_n.log" "$PY" -u -B "$S/finetune.py" --name c2x2_n --updates 2000 --w_native 1 --dataset pusht_expert_train --holdout_seeds $HOLD
step "$STUDY_DATA/runs/ft_logs/c2x2_nr.log" "$PY" -u -B "$S/finetune.py" --name c2x2_nr --updates 2000 --w_native 1 --w_roll 1 --dataset pusht_expert_train --holdout_seeds $HOLD
for NAME in c2x2_n c2x2_nr; do
  for s in 200 201 202 203 204 205 206 207 208 209; do
    "$S/run_official.sh" "$NAME" "${NAME}_u2000" $s || { echo "评测失败: $NAME 种子 $s"; exit 1; }
  done
done
echo "2x2 全部完成"
