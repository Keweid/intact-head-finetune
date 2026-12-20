#!/bin/sh
# 给 SADL 底座缓存 PushT 潜变量（可续跑）。用法: run_sadl_latents.sh [训练种子...，默认 3072 3073 3074，依次进行]
# 与 Cube 评测同时运行时的内存保护：
# 交换区占用超过 14 GB 就暂停本任务，降到 9 GB 以下再继续。
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
L=$STUDY_DATA/runs/ft_logs
cd "$STUDY_DATA" || exit 1
swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/' | cut -d. -f1; }
for SEED in ${@:-3072 3073 3074}; do
  NAME=sadl_pusht_s$SEED
  [ "$(cat $STUDY_DATA/latents/$NAME/z.done 2>/dev/null)" = 2336736 ] && { echo "$NAME 已缓存"; continue; }
  nice -n 5 "$PY" -u -B "$S/sadl_cache_latents.py" $NAME pusht_expert_train 2000 > "$L/cache_$NAME.log.raw" 2>&1 &
  PID=$!; PAUSED=0
  while kill -0 $PID 2>/dev/null; do
    USED=$(swap_mb)
    if [ "$PAUSED" = 0 ] && [ "$USED" -gt 14000 ]; then kill -STOP $PID; PAUSED=1; echo "$(date +%H:%M) 交换区 ${USED}M，暂停 $NAME"; fi
    if [ "$PAUSED" = 1 ] && [ "$USED" -lt 9000 ]; then kill -CONT $PID; PAUSED=0; echo "$(date +%H:%M) 交换区 ${USED}M，继续 $NAME"; fi
    sleep 20
  done
  wait $PID; RC=$?
  grep -v -E 'objc\[|INFO' "$L/cache_$NAME.log.raw" > "$L/cache_$NAME.log"; rm -f "$L/cache_$NAME.log.raw"
  [ $RC -eq 0 ] || { echo "$NAME 缓存失败 exit=$RC"; exit 1; }
  echo "$NAME 缓存完成 $(date +%H:%M) $(tail -2 "$L/cache_$NAME.log" | head -1)"
done
