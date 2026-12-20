#!/bin/sh
# CLEAR-LeWM v0.8 评测下的 Cube，全流程（约定见 protocol_confirm.md“CLEAR-LeWM v0.8 评测下的 Cube”）。
# 依次：出题并核对官方清单 → 随机策略核对本机环境 → 重新微调两个动作头 → 第一遍评测 → 官方清单上的第二遍。
# Cube 评测很占内存，全程一次只跑一路。已有结果的评测会跳过，可以从中断处续跑。运行期间不要修改 run_clear.sh 和 mac_clear_eval.py。
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
BASE=intact_goal_cube_s0_p77_v1
HOLD=$STUDY_DATA/clear_manifests/cube/holdout_episodes.json
CANON="0 1 42"; EXTRA="200 201 202 203 204 205 206 207 208 209"
export TASK=cube
cd "$STUDY_DATA" || exit 1
evaluate() {  # evaluate <标签> <检查点目录名或 random> <清单种子列表>
  for LEVEL in moderate strict; do for SEED in $3; do
    [ -f "$STUDY_DATA/runs/clear/$1/cube-$LEVEL-seed$SEED.json" ] && continue
    "$S/run_clear.sh" $1 $2 direct $LEVEL $SEED || exit 1
  done; done
}
tune() {  # tune <名称> <finetune.py 的损失权重参数...>
  NAME=$1; shift
  [ -e "$STUDY_DATA/checkpoints/${NAME}_u2000/weights_epoch_1.pt" ] && return 0
  LOG=$STUDY_DATA/runs/ft_logs/$NAME.log
  "$PY" -u -B "$S/finetune.py" --name $NAME --base $BASE --dataset ogbench/cube_single_expert --updates 2000 --seed 0 "$@" \
    --holdout_seeds 0 1 42 100 101 102 103 104 105 106 107 108 109 200 201 202 203 204 205 206 207 208 209 300 301 302 303 304 305 306 307 308 309 \
    --holdout_episodes "$HOLD" > "$LOG.raw" 2>&1; RC=$?
  grep -v -E "objc\[|INFO" "$LOG.raw" > "$LOG"; rm -f "$LOG.raw"
  [ $RC -eq 0 ] || { echo "微调失败 exit=$RC: $LOG"; exit 1; }
  echo "$NAME 微调完成 $(date +%H:%M)"
}
"$PY" -B "$S/clear_manifests.py" cube $EXTRA 2>&1 | grep -v 'objc\[' > "$STUDY_DATA/runs/ft_logs/clear_manifests_cube.out" || { echo "出题失败"; exit 1; }
tail -1 "$STUDY_DATA/runs/ft_logs/clear_manifests_cube.out"
[ -f "$HOLD" ] || { echo "官方清单未能复现，停止"; cat "$STUDY_DATA/runs/ft_logs/clear_manifests_cube.out"; exit 1; }
evaluate cube_random random "$CANON"
# 约定：任何一份官方清单上随机策略的成功数与参考结果相差超过 5 局，就停下来查原因。
"$PY" -I - <<'PY' || { echo "随机策略与参考结果相差过大，停止"; exit 1; }
import json, os, sys
J = os.environ['STUDY_DATA']
C = os.environ.get('CLEAR_ROOT', J + '/downloads/clear-lewm-v0.8')
worst = 0
for level in ('moderate', 'strict'):
    for seed in (0, 1, 42):
        ref = json.load(open(f'{C}/results/v0.5/cube-{level}-random-seed{seed}-n100.json'))['episode_successes']
        mine = json.load(open(f'{J}/runs/clear/cube_random/cube-{level}-seed{seed}.json'))['episode_successes']
        print(f'随机策略 {level} 种子 {seed}: 参考 {sum(ref)}，本机 {sum(mine)}，逐局一致 {sum(a == b for a, b in zip(ref, mine))} / 100')
        worst = max(worst, abs(sum(ref) - sum(mine)))
sys.exit(1 if worst > 5 else 0)
PY
echo "环境核对通过 $(date +%H:%M)"
tune cubeclear_main --w_native 1 --w_plan 1
tune cubeclear_roll --w_native 1 --w_roll 1 --w_plan 1
for PAIR in "cube_base $BASE" "cubeclear_main cubeclear_main_u2000" "cubeclear_roll cubeclear_roll_u2000"; do set -- $PAIR; evaluate $1 $2 "$CANON $EXTRA"; done
echo "第一遍完成 $(date +%H:%M)"
for PAIR in "cube_base_r2 $BASE" "cubeclear_main_r2 cubeclear_main_u2000" "cubeclear_roll_r2 cubeclear_roll_u2000"; do set -- $PAIR; evaluate $1 $2 "$CANON"; done
echo "官方清单上的第二遍完成 $(date +%H:%M)"
