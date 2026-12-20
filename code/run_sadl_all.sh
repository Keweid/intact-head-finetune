#!/bin/sh
# SADL 版 INTACT 上的重复检验，全流程（约定见 protocol_confirm.md“SADL 版 INTACT 上的重复检验”）。
# 依次：三个底座各微调一个动作头 → 不搜索第一遍（评测种子 0、1、42 和确认集 200 到 209）→ 确认集第二遍 → 带搜索一遍。
# 已有结果的评测会跳过，可以从中断处续跑。可能与 Cube 评测同时运行：交换区占用超过 14 GB 时先等待。
# 用法: run_sadl_all.sh [并行数，默认 2]
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
L=$STUDY_DATA/runs/ft_logs
P=${1:-2}
BASES="3072 3073 3074"; PUBLISHED="0 1 42"; CONFIRM="200 201 202 203 204 205 206 207 208 209"
cd "$STUDY_DATA" || exit 1
wait_mem() { while [ "$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/' | cut -d. -f1)" -gt 14000 ]; do sleep 30; done; }
for B in $BASES; do
  NAME=sadlft_s$B
  [ -f "$STUDY_DATA/checkpoints/${NAME}_u2000/train_log.json" ] && continue
  while [ "$(cat $STUDY_DATA/latents/sadl_pusht_s$B/z.done 2>/dev/null)" != 2336736 ]; do  # 潜变量还在缓存就等它
    pgrep -f "sadl_cache_latents.py sadl_pusht_s$B" > /dev/null || { sleep 5; [ "$(cat $STUDY_DATA/latents/sadl_pusht_s$B/z.done 2>/dev/null)" = 2336736 ] || { echo "底座 $B 的潜变量没有缓存完，也没有在缓存"; exit 1; }; }
    sleep 30
  done
  wait_mem
  "$PY" -u -B "$S/sadl_finetune.py" --name $NAME --base sadl_pusht_s$B --updates 2000 --seed 0 --w_native 1 --w_plan 1 \
    --holdout_seeds 0 1 42 100 101 102 103 104 105 106 107 108 109 200 201 202 203 204 205 206 207 208 209 \
    --holdout_episodes "$STUDY_DATA/clear_manifests/pusht/holdout_episodes.json" > "$L/$NAME.log.raw" 2>&1; RC=$?
  grep -v -E "objc\[|INFO" "$L/$NAME.log.raw" > "$L/$NAME.log"; rm -f "$L/$NAME.log.raw"
  [ $RC -eq 0 ] || { echo "$NAME 微调失败 exit=$RC，见 $L/$NAME.log"; exit 1; }
  echo "$NAME 微调完成 $(date +%H:%M) $(tail -2 "$L/$NAME.log" | head -1)"
done
batch() {  # batch <标签后缀> <direct|guarded_a> <评测种子列表>
  SUFFIX=$1; PLANNER=$2; SEEDS=$3; JOBS=""
  for B in $BASES; do
    for PAIR in "sadl_base_s$B:sadl_pusht_s$B" "sadlft_s$B:sadlft_s${B}_u2000"; do
      TAG=${PAIR%%:*}$SUFFIX; CK=${PAIR##*:}
      for SEED in $SEEDS; do
        [ -f "$STUDY_DATA/runs/$TAG/s$SEED/evaluation.txt.json" ] || JOBS="$JOBS$TAG $CK $PLANNER $SEED
"
      done
    done
  done
  [ -z "$JOBS" ] && return 0
  wait_mem
  # 每一局评测开始前都看一眼交换区：占用高（Cube 评测正在峰值）就先等
  printf '%s' "$JOBS" | xargs -P $P -L 1 sh -c 'while [ "$(sysctl -n vm.swapusage | sed -E "s/.*used = ([0-9.]+)M.*/\\1/" | cut -d. -f1)" -gt 14000 ]; do sleep 20; done; exec "$0" "$@"' "$S/run_sadl.sh" || { echo "有评测失败"; exit 1; }
}
batch "" direct "$PUBLISHED $CONFIRM"; echo "不搜索第一遍完成 $(date +%H:%M)"
batch _r2 direct "$CONFIRM"; echo "确认集第二遍完成 $(date +%H:%M)"
batch _ga guarded_a "$CONFIRM"; echo "带搜索完成 $(date +%H:%M)"
