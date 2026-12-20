#!/bin/sh
# 用法: run_variant.sh <名称> <步数> [finetune.py 的其余参数...]
# 微调一个动作头，然后在 3 个官方评测种子和 10 个开发种子上评测（共 1,300 局）。
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
NAME=$1; UPDATES=$2; shift 2
mkdir -p $STUDY_DATA/runs/ft_logs
cd $STUDY_DATA || exit 1
# 运行一个 Python 步骤：完整输出先落盘，再滤掉无关行；步骤失败就中止，避免后面评测到同名的旧检查点。
step() {
  LOG=$1; shift
  "$@" > "$LOG.raw" 2>&1; RC=$?
  grep -v -E "objc\[|INFO" "$LOG.raw" > "$LOG"; rm -f "$LOG.raw"
  [ $RC -eq 0 ] || { echo "步骤失败 exit=$RC: $LOG"; exit 1; }
}
step "$STUDY_DATA/runs/ft_logs/$NAME.log" "$PY" -u -B "$S/finetune.py" --name "$NAME" --updates "$UPDATES" "$@"
case " $* " in *" --align "*) export INTACT_ALIGN=1 ;; esac
for s in 0 1 42 100 101 102 103 104 105 106 107 108 109; do
  "$S/run_official.sh" "$NAME" "${NAME}_u$UPDATES" $s
done
