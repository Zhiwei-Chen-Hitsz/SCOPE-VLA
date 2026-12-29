#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")"
root=$PWD
if [[ -f .env ]]; then source .env; fi
P=${BALL_PYTHON:-python3}
case "${1:-}" in
    convert|prepare|train) mode=$1; shift ;;
    *) echo 'bash train.sh convert|prepare|train [model]' >&2; "$P" -B deploy/ball_profiles.py --help >&2; exit 2 ;;
esac
profile=()
if [[ $# -gt 0 && $1 != -* ]]; then profile=("$1"); shift; fi
name=$("$P" -B deploy/ball_profiles.py "${profile[@]}")
dataset=${BALL_DATASET:-"$root/data/baseline"}
if [[ $mode == convert ]]; then
    if [[ -z ${BALL_RAW:-} ]]; then
        "$P" -B data/verify.py
        BALL_RAW="$root/data/raw/2026-12-10"
    fi
    exec "$P" -B preprocess/convert.py --input "$BALL_RAW" --output "$dataset" "$@"
fi
if (( $# )); then echo "unexpected argument for $mode: $1" >&2; exit 2; fi
if [[ -f data.sha256 ]]; then (cd "$dataset" && sha256sum -c --quiet "$root/data.sha256"); fi
mkdir -p work
run=$(mktemp -d "$root/work/$name.XXXXXXXX")
"$P" -B training/materialize.py "$name" "$run/src"
cd "$run/src"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PI05_BATCH_SIZE=256 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SIM_RUN="$name" SIM_LAMBDA=0 SIM_STATS="$PWD/assets/pi05_ball/local/ball/norm_stats.json"
entry=train_ball.py
args=(--dataset-root "$dataset" --repo-id local/ball --assets-base-dir "$PWD/assets")
echo "Run directory $PWD"
"$P" "$entry" prepare "${args[@]}" | tee prepare.log
expected=$("$P" -c 'import json,sys;print(json.load(open(sys.argv[1]))["stats_sha256"])' "$root/profiles.json")
echo "$expected  $SIM_STATS" | sha256sum -c -
sha256sum -c --quiet source.sha256
if [[ $mode == prepare ]]; then exit; fi
base=${BALL_BASE:?set BALL_BASE to the base pi05 params directory}
if [[ -f "$root/base.sha256" ]]; then (cd "$base" && sha256sum -c --quiet "$root/base.sha256"); fi
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>500{exit 1} END{if(NR!=8)exit 1}'
save=1096
if [[ $name == R20All-Ref ]]; then save=548; fi
"$P" -u "$entry" train "${args[@]}" --exp-name "$name" --seed 20261216 \
  --checkpoint-base-dir "${BALL_OUTPUT:-$root/work}/$(basename "$run")/ckpt" \
  --weight-loader.params-path "$base" --num-workers 8 --fsdp-devices 8 --no-wandb-enabled \
  --lr-schedule.peak-lr 2.5e-5 --lr-schedule.decay-lr 2.5e-6 --lr-schedule.warmup-steps 109 \
  --lr-schedule.decay-steps 1096 --log-interval 1 --save-interval "$save" 2>&1 | tee train.log
