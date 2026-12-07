#!/usr/bin/env bash
# Smoke the whole SFT path on a card that is NOT the training card: corpus ->
# checker -> a short real run with Comet on. Meant for the 4x A2 box (160), where
# the point is to prove the code and the wiring, not to learn anything.
#
#   PY=/path/to/python BASE=/path/to/best.pt ./scripts/smoke_sft_160.sh
#   BASE=... MAX_STEPS=60 ./scripts/smoke_sft_160.sh
#
# Everything is a knob so the same script reproduces the run in the log.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
BASE="${BASE:?set BASE to a checkpoint instruct.py can load}"
DATA="${DATA:-$ROOT/datasets/sft_smoke}"
CKPT_DIR="${CKPT_DIR:-$ROOT/checkpoints/sft_smoke}"
MAX_STEPS="${MAX_STEPS:-20}"
EXAMPLES="${EXAMPLES:-300}"
MICRO="${MICRO:-1024}"
ACCUM="${ACCUM:-2}"
mkdir -p "$ROOT/logs" "$CKPT_DIR"
LOG="$ROOT/logs/sft_smoke_$(date +%m%d-%H%M%S).log"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$ROOT/../lyra/hf_cache}"
export COMET_PROJECT="${COMET_PROJECT:-lyra}"
export COMET_WORKSPACE="${COMET_WORKSPACE:-laurencecao}"

{
  echo "=== $(date -Is) smoke on $(hostname) ==="
  echo "py=$PY base=$BASE data=$DATA steps=$MAX_STEPS micro=$MICRO accum=$ACCUM"

  if [[ ! -f "$DATA/meta.json" ]]; then
    echo "--- build corpus ($EXAMPLES examples, lyra only) ---"
    "$PY" -u "$ROOT/sft_data.py" --out "$DATA" \
      --pretrain-dir "$ROOT/datasets/pretrain" --only lyra --max-examples "$EXAMPLES"
  else
    echo "--- corpus already built: $DATA ---"
  fi

  echo "--- check corpus ---"
  "$PY" "$ROOT/scripts/check_sft.py" --data-dir "$DATA" --sample 300 --decode 1

  echo "--- train $MAX_STEPS steps ---"
  "$PY" -u "$ROOT/instruct.py" \
    --data-dir "$DATA" --base "$BASE" --ckpt-dir "$CKPT_DIR" \
    --micro-tokens "$MICRO" --accum-steps "$ACCUM" \
    --max-steps "$MAX_STEPS" --eval-every 10 --eval-batches 3 --log-every 5 \
    --comet-every 5 --comet-layer-every 10 \
    --comet-name "sft-smoke-$(date +%m%d-%H%M)" --comet-tags "sft,smoke,160" \
    --no-compile
  echo "=== $(date -Is) smoke done ==="
} 2>&1 | tee "$LOG"
