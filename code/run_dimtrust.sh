#!/bin/sh
# 确认实验的全流程（约定见 protocol.md）：测量 → 原始模型评测 → 每个微调种子：六个臂微调，再逐个评测。
# 已完成的测量、微调、评测会跳过，可以从中断处续跑。评测一次只跑一路。
# 结果写到 $STUDY_DATA/pilot_runs/ 下，不进入 verify.py 核查的 $STUDY_DATA/runs/。微调后的检查点写到 $STUDY_DATA/checkpoints/；
# 本研究在判读之后把它们挪到了 $STUDY_DATA/pilot_checkpoints/（dim_score.py 两处都会找）。
: "${STUDY_DATA:?set STUDY_DATA to the data root (see README)}"
: "${INTACT_REPO:?set INTACT_REPO to a checkout of zju3dv/INTACT-JEPA}"
export STUDY_DATA INTACT_REPO
PY=${PYTHON:-python}
S=$(cd "$(dirname "$0")" && pwd)
T=$S
BASE=intact_goal_cube_s0_p77_v1
OUT=$STUDY_DATA/pilot_runs
HOLD="0 1 42 100 101 102 103 104 105 106 107 108 109 200 201 202 203 204 205 206 207 208 209 300 301 302 303 304 305 306 307 308 309 400 401 402 403 404 405 406 407 408 409"
FRESH="400 401 402 403 404 405 406 407 408 409"
MEASURE=$OUT/dimA_measure.json
unset SOLVER MODE INTACT_ALIGN INTACT_RENDER_FIX INTACT_SWAP_FROM INTACT_SWAP_DIMS
export STABLEWM_HOME=$STUDY_DATA
mkdir -p "$OUT/ft_logs" || exit 1
say() { echo "$(date '+%m-%d %H:%M') $*" | tee -a "$OUT/dimA_progress.log"; }

weights() { "$PY" -c "import json,sys;print(','.join(str(x) for x in json.load(open(sys.argv[1]))['weights'][sys.argv[2]]))" "$MEASURE" "$1"; }

tune() {   # tune <名称> <脚本> <DIM_WEIGHTS 或 -> <损失权重参数...>
  NAME=$1; SCRIPT=$2; W=$3; shift 3
  [ -e "$STUDY_DATA/checkpoints/${NAME}_u2000/train_log.json" ] || [ -e "$STUDY_DATA/pilot_checkpoints/${NAME}_u2000/train_log.json" ] && return 0
  LOG=$OUT/ft_logs/$NAME.log
  if [ "$W" = "-" ]; then
    "$PY" -u -B "$SCRIPT" --name $NAME --base $BASE --dataset ogbench/cube_single_expert --updates 2000 "$@" --holdout_seeds $HOLD > "$LOG.raw" 2>&1
  else
    DIM_WEIGHTS=$W "$PY" -u -B "$SCRIPT" --name $NAME --base $BASE --dataset ogbench/cube_single_expert --updates 2000 "$@" --holdout_seeds $HOLD > "$LOG.raw" 2>&1
  fi
  RC=$?
  grep -v -E "objc\[|INFO" "$LOG.raw" > "$LOG"; rm -f "$LOG.raw"
  [ $RC -eq 0 ] || { say "微调失败 $NAME exit=$RC"; exit 1; }
  say "微调完成 $NAME"
}

evaluate() {   # evaluate <标签> <检查点目录名>
  TAG=$1; CKPT=$2
  D=$OUT/$TAG
  mkdir -p "$D" && cd "$D" || exit 1
  for SEED in $FRESH; do
    [ -e "$D/trace_s$SEED.npz" ] && continue
    export INTACT_TRACE=$D/trace_s$SEED.npz
    "$PY" -B "$S/mac_eval.py" --config-name=cube solver=direct \
      policy=$CKPT/weights_epoch_1.pt seed=$SEED eval.num_eval=100 eval.protocol=official \
      eval.inference_mode=direct cache_dir=$STUDY_DATA sdpa_backend=math \
      output.filename=pilot_runs/$TAG/cube_direct_s${SEED}.txt hydra.run.dir=$D/hydra_s$SEED > "$D/s$SEED.log" 2>&1
    RC=$?
    [ $RC -eq 0 ] || { rm -f "$INTACT_TRACE"; say "评测失败 $TAG 评测种子 $SEED exit=$RC"; exit 1; }
  done
  say "评测完成 $TAG"
}

if [ ! -e "$MEASURE" ]; then
  "$PY" -u -B "$T/dim_measure.py" "$MEASURE" > "$OUT/ft_logs/dimA_measure.log.raw" 2>&1 || { say "测量失败"; exit 1; }
  grep -v -E "objc\[|INFO" "$OUT/ft_logs/dimA_measure.log.raw" > "$OUT/ft_logs/dimA_measure.log"; rm -f "$OUT/ft_logs/dimA_measure.log.raw"
  say "测量完成"
fi
W_RULE=$(weights rule); W_HAND=$(weights hand); W_MIRROR=$(weights mirror); W_DATA=$(weights dataw)
[ -n "$W_RULE" ] && [ -n "$W_HAND" ] && [ -n "$W_MIRROR" ] && [ -n "$W_DATA" ] || { say "读不到逐维权重"; exit 1; }
say "逐维权重 rule=$W_RULE hand=$W_HAND mirror=$W_MIRROR dataw=$W_DATA"

evaluate dimA_base $BASE
for F in ${FT_SEEDS:-0 1 2}; do
  tune dimA_main_f$F    "$S/finetune.py"     -          --seed $F --w_native 1 --w_plan 1
  tune dimA_uniform_f$F "$S/finetune.py"     -          --seed $F --w_native 1 --w_roll 1 --w_plan 1
  tune dimA_rule_f$F    "$T/dim_finetune.py" $W_RULE    --seed $F --w_native 1 --w_roll 1 --w_plan 1
  tune dimA_hand_f$F    "$T/dim_finetune.py" $W_HAND    --seed $F --w_native 1 --w_roll 1 --w_plan 1
  tune dimA_mirror_f$F  "$T/dim_finetune.py" $W_MIRROR  --seed $F --w_native 1 --w_roll 1 --w_plan 1
  tune dimA_dataw_f$F   "$T/dim_finetune.py" $W_DATA    --seed $F --w_native 1 --w_roll 1 --w_plan 1
  for ARM in main uniform rule hand mirror dataw; do
    evaluate dimA_${ARM}_f$F dimA_${ARM}_f${F}_u2000
  done
  say "微调种子 $F 全部完成"
done
say "全流程完成"
