#!/bin/sh
# 为 CLEAR 评测重新微调：与确认性检验相同的设置，另外排除 CLEAR 题目清单用到的全部示范。
# 用法: run_clear_ft.sh   （依次微调 clear_s0、clear_s42、clear_s3072、clearroll_s0；已存在的不覆盖）
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
HOLD=$STUDY_DATA/clear_manifests/pusht/holdout_episodes.json
cd "$STUDY_DATA" || exit 1
one() {
  NAME=$1; BASE=$2; shift 2
  [ -e "$STUDY_DATA/checkpoints/${NAME}_u2000" ] && { echo "已存在 ${NAME}_u2000，跳过"; return 0; }
  LOG=$STUDY_DATA/runs/ft_logs/$NAME.log
  "$PY" -u -B "$S/finetune.py" --name $NAME --base $BASE --seed 0 --updates 2000 --w_native 1 --w_plan 1 "$@" \
    --holdout_seeds 0 1 42 100 101 102 103 104 105 106 107 108 109 200 201 202 203 204 205 206 207 208 209 \
    --holdout_episodes "$HOLD" > "$LOG.raw" 2>&1; RC=$?
  grep -v -E "objc\[|INFO" "$LOG.raw" > "$LOG"; rm -f "$LOG.raw"
  [ $RC -eq 0 ] || { echo "微调失败 exit=$RC: $LOG"; exit 1; }
  echo "$NAME 微调完成 $(date +%H:%M)"
}
one clear_s0 intact_goal_pusht_s0_p77_v1
one clear_s42 intact_goal_pusht_s42_p77_v1
one clear_s3072 intact_goal_pusht_s3072_p77_v1
one clearroll_s0 intact_goal_pusht_s0_p77_v1 --w_roll 1
echo "全部微调完成 $(date +%H:%M)"
