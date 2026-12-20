#!/bin/sh
# 用法: run_clear_batch.sh <并行数> <标签> <检查点目录名> <direct|guarded_a> [<标签> <检查点目录名> <模式> ...]
# 对每个（标签、检查点、模式），在两档、13 个清单种子（官方 0、1、42 和额外 200 到 209）上各评测一次，并行运行。
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
P=$1; shift
JOBS=$(mktemp)
while [ $# -ge 3 ]; do
  for LEVEL in moderate strict; do for SEED in 0 1 42 200 201 202 203 204 205 206 207 208 209; do
    echo "$1 $2 $3 $LEVEL $SEED" >> "$JOBS"
  done; done
  shift 3
done
xargs -P "$P" -L 1 "$S/run_clear.sh" < "$JOBS"
RC=$?
rm -f "$JOBS"
echo "批次结束 exit=$RC $(date +%H:%M)"
exit $RC
