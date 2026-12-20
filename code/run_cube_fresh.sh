#!/bin/sh
# 用法: run_cube_fresh.sh <plain|swap>
# 与 run_cube_conf.sh fresh 做的事相同，只是拆成两路以便并行（两者不要同时用）：
#   plain  cubeconf_main 和 cubeconf_roll 在全新题目（评测种子 300 到 309）上的评测
#   swap   全新题目上的两种夹爪互换
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
BASE=intact_goal_cube_s0_p77_v1
FRESH="300 301 302 303 304 305 306 307 308 309"
unset SOLVER MODE INTACT_ALIGN INTACT_RENDER_FIX INTACT_SWAP_FROM INTACT_SWAP_DIMS
cd $STUDY_DATA || exit 1
plain() {
  for s in $FRESH; do
    [ -e "$STUDY_DATA/runs/$1/trace_s$s.npz" ] && continue
    env TASK=cube "$S/run_official.sh" $1 $2 $s || exit 1
  done
}
swap() {
  for s in $FRESH; do
    [ -e "$STUDY_DATA/runs/$1/trace_s$s.npz" ] && continue
    env TASK=cube INTACT_SWAP_FROM=$3/weights_epoch_1.pt INTACT_SWAP_DIMS=4 "$S/run_official.sh" $1 $2 $s || exit 1
  done
}
case "$1" in
plain)
  plain cubeconf_main cubeconf_main_u2000
  plain cubeconf_roll cubeconf_roll_u2000
  ;;
swap)
  swap cubeswap_rescue cubeconf_main_u2000 $BASE
  swap cubeswap_induce $BASE cubeconf_main_u2000
  ;;
*) echo "用法: run_cube_fresh.sh <plain|swap>"; exit 2 ;;
esac
echo "run_cube_fresh $1 完成 $(date +%H:%M)"
