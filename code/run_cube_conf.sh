#!/bin/sh
# 用法: run_cube_conf.sh <ft|check|base|fresh|dev|orig>
# Cube 全新确认集与夹爪互换（约定见 protocol_confirm.md“Cube：全新确认集与夹爪互换”）。
#   ft     微调 cubeconf_main（原设置）和 cubeconf_roll（修订设置），多留出评测种子 300 到 309 抽到的示范
#   check  互换评测框架的自检（评测种子 100）
#   base   原始模型在全新题目上的评测
#   fresh  两个新检查点在全新题目上的评测，然后是全新题目上的两种互换
#   dev    开发题目（100 到 109）上的两种互换，微调模型用 cubefix_ref
#   orig   原确认题目（200 到 209）上的两种互换，微调模型用 ft_cube_s0
# 已有轨迹的评测种子会跳过，可以从中断处续跑。运行期间不要修改 run_official.sh 和 mac_eval.py。
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
BASE=intact_goal_cube_s0_p77_v1
FRESH="300 301 302 303 304 305 306 307 308 309"
DEV="100 101 102 103 104 105 106 107 108 109"
ORIG="200 201 202 203 204 205 206 207 208 209"
unset SOLVER MODE INTACT_ALIGN INTACT_RENDER_FIX INTACT_SWAP_FROM INTACT_SWAP_DIMS
cd $STUDY_DATA || exit 1
plain() {  # plain <标签> <检查点> <评测种子列表>
  for s in $3; do
    [ -e "$STUDY_DATA/runs/$1/trace_s$s.npz" ] && continue
    env TASK=cube "$S/run_official.sh" $1 $2 $s || exit 1
  done
}
swap() {   # swap <标签> <被评测的检查点> <供体检查点> <供体提供的通道> <评测种子列表>
  for s in $5; do
    [ -e "$STUDY_DATA/runs/$1/trace_s$s.npz" ] && continue
    env TASK=cube INTACT_SWAP_FROM=$3/weights_epoch_1.pt INTACT_SWAP_DIMS=$4 "$S/run_official.sh" $1 $2 $s || exit 1
  done
}
tune() {   # tune <名称> <finetune.py 的损失权重参数...>
  NAME=$1; shift
  [ -e "$STUDY_DATA/checkpoints/${NAME}_u2000/weights_epoch_1.pt" ] && return 0
  LOG=$STUDY_DATA/runs/ft_logs/$NAME.log
  "$PY" -u -B "$S/finetune.py" --name $NAME --base $BASE --dataset ogbench/cube_single_expert --updates 2000 --seed 0 "$@" \
    --holdout_seeds 0 1 42 $DEV $ORIG $FRESH > "$LOG.raw" 2>&1; RC=$?
  grep -v -E "objc\[|INFO" "$LOG.raw" > "$LOG"; rm -f "$LOG.raw"
  [ $RC -eq 0 ] || { echo "微调失败 exit=$RC: $LOG"; exit 1; }
  echo "$NAME 微调完成 $(date +%H:%M)"
}
case "$1" in
ft)
  tune cubeconf_main --w_native 1 --w_plan 1
  tune cubeconf_roll --w_native 1 --w_roll 1 --w_plan 1
  ;;
check)
  swap cubeswap_check_self cubefix_ref_u2000 cubefix_ref_u2000 4 100
  swap cubeswap_check_all $BASE cubefix_ref_u2000 0,1,2,3,4 100
  ;;
base)
  plain cubeconf_base $BASE "$FRESH"
  ;;
fresh)
  plain cubeconf_main cubeconf_main_u2000 "$FRESH"
  plain cubeconf_roll cubeconf_roll_u2000 "$FRESH"
  swap cubeswap_rescue cubeconf_main_u2000 $BASE 4 "$FRESH"
  swap cubeswap_induce $BASE cubeconf_main_u2000 4 "$FRESH"
  ;;
dev)
  swap cubeswap_rescue_dev cubefix_ref_u2000 $BASE 4 "$DEV"
  swap cubeswap_induce_dev $BASE cubefix_ref_u2000 4 "$DEV"
  ;;
orig)
  swap cubeswap_rescue_orig ft_cube_s0_u2000 $BASE 4 "$ORIG"
  swap cubeswap_induce_orig $BASE ft_cube_s0_u2000 4 "$ORIG"
  ;;
*) echo "用法: run_cube_conf.sh <ft|check|base|fresh|dev|orig>"; exit 2 ;;
esac
echo "run_cube_conf $1 完成 $(date +%H:%M)"
