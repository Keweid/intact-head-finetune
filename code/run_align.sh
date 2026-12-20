#!/bin/sh
# 用法: run_align.sh <ft|base>
# 动作历史对齐的 2×2 对照（约定见 protocol_confirm.md“动作历史对齐的 2×2 对照”）。
#   ft:   在对齐展开上微调 ft_align，再评测 D（对齐）、F（官方展开）、每段重新规划
#   base: 评测 B（原始权重，对齐展开）和 E（ft_fixed 权重，对齐展开）
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
unset TASK SOLVER MODE INTACT_ALIGN INTACT_RENDER_FIX
cd $STUDY_DATA || exit 1
step() {
  LOG=$1; shift
  "$@" > "$LOG.raw" 2>&1; RC=$?
  grep -v -E "objc\[|INFO" "$LOG.raw" > "$LOG"; rm -f "$LOG.raw"
  [ $RC -eq 0 ] || { echo "步骤失败 exit=$RC: $LOG"; exit 1; }
}
ev() {   # ev <标签> <检查点> <评测种子> [覆盖...]：官方展开；已有轨迹则跳过
  [ -e "$STUDY_DATA/runs/$1/trace_s$3.npz" ] && return 0
  env -u INTACT_ALIGN "$S/run_official.sh" "$@"
}
eva() {  # 同上，但用对齐展开
  [ -e "$STUDY_DATA/runs/$1/trace_s$3.npz" ] && return 0
  env INTACT_ALIGN=1 "$S/run_official.sh" "$@"
}
ALL="200 201 202 203 204 205 206 207 208 209 0 1 42"
case "$1" in
ft)
  [ -e "$STUDY_DATA/checkpoints/ft_align_u2000/weights_epoch_1.pt" ] || step "$STUDY_DATA/runs/ft_logs/ft_align.log" "$PY" -u -B "$S/finetune.py" --name ft_align --seed 0 --updates 2000 --w_native 1 --w_plan 1 --align \
    --holdout_seeds 0 1 42 100 101 102 103 104 105 106 107 108 109 200 201 202 203 204 205 206 207 208 209
  for s in $ALL; do eva ft_align ft_align_u2000 $s || exit 1; done
  for s in $ALL; do ev ft_align_off ft_align_u2000 $s || exit 1; done
  for s in 200 201 202 203 204 205 206 207 208 209; do eva ft_align_rh1 ft_align_u2000 $s plan_config.receding_horizon=1 || exit 1; done
  ;;
base)
  for s in $ALL; do eva base_align intact_goal_pusht_s0_p77_v1 $s || exit 1; done
  for s in $ALL; do eva ft_fixed_evalalign ft_fixed_u2000 $s || exit 1; done
  ;;
*) echo "用法: run_align.sh <ft|base>"; exit 2 ;;
esac
echo "run_align $1 全部完成 $(date +%H:%M)"
