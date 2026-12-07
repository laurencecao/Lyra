#!/usr/bin/env bash
# Launch phase-2 SFT on the training card.
#
# The script exists for two reasons:
#
#   1. WAIT_FOR_PRETRAIN=1 blocks until pretraining has written final.pt AND its
#      process is gone. Starting SFT while a 34 h pretrain still holds the card is
#      how a run dies: SFT asks for its own 20-25 GB and either OOMs the pretrain
#      or slows it until a watchdog kills it.
#   2. a memory ladder. 8,192 tokens in one micro-batch is the plan, but masked CE
#      adds temporaries the pretrain loop does not have. If rung 1 OOMs, 4096x2 and
#      2048x4 keep tokens/step at 8,192, so the 5e-5 LR keeps the same meaning and
#      the two runs stay comparable.
#
#   ./scripts/launch_sft.sh                          # straight launch, ladder on
#   WAIT_FOR_PRETRAIN=1 ./scripts/launch_sft.sh      # wait for pretrain to finish
#   LADDER="4096 2" ./scripts/launch_sft.sh          # one rung only
#   MAX_STEPS=20 ./scripts/launch_sft.sh             # smoke through the same path
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PY:-$ROOT/.venv/bin/python}"
PRETRAIN_DIR="${PRETRAIN_DIR:-$ROOT/checkpoints/pretrain}"
BASE="${BASE:-$PRETRAIN_DIR/best.pt}"
DATA_DIR="${DATA_DIR:-$ROOT/datasets/sft}"
CKPT_DIR="${CKPT_DIR:-$ROOT/checkpoints/instruct}"
LADDER="${LADDER:-8192 1|4096 2|2048 4}"
MAX_STEPS="${MAX_STEPS:-0}"
EVAL_EVERY="${EVAL_EVERY:-200}"
EVAL_BATCHES="${EVAL_BATCHES:-32}"
COMET_EVERY="${COMET_EVERY:-10}"
COMET_LAYER_EVERY="${COMET_LAYER_EVERY:-50}"
CHECKPOINT="${CHECKPOINT:-full}"
WAIT_FOR_PRETRAIN="${WAIT_FOR_PRETRAIN:-0}"
WAIT_TIMEOUT_MIN="${WAIT_TIMEOUT_MIN:-240}"

export COMET_PROJECT="${COMET_PROJECT:-lyra}"
export COMET_TAGS="${COMET_TAGS:-sft,phase2}"
mkdir -p "$ROOT/logs" "$CKPT_DIR"
RUN_NAME="${COMET_NAME:-sft-$(date +%m%d-%H%M)}"

wait_for_pretrain() {
  echo "[launch] waiting for pretraining to finish (final.pt + no train.py process)"
  local deadline=$(( $(date +%s) + WAIT_TIMEOUT_MIN * 60 ))
  while :; do
    if [[ -f "$PRETRAIN_DIR/final.pt" ]] && ! pgrep -f "train.py" >/dev/null 2>&1; then
      echo "[launch] pretraining done: $(ls -l "$PRETRAIN_DIR/final.pt")"
      return 0
    fi
    if (( $(date +%s) > deadline )); then
      echo "[launch] timed out after ${WAIT_TIMEOUT_MIN}min waiting for pretraining" >&2
      return 1
    fi
    sleep 30
  done
}

if [[ "$WAIT_FOR_PRETRAIN" == "1" ]]; then
  wait_for_pretrain
fi

if [[ ! -f "$BASE" ]]; then
  echo "[launch] missing base checkpoint: $BASE" >&2
  exit 2
fi

LOG="$ROOT/logs/$RUN_NAME.log"
echo "[launch] base=$BASE data=$DATA_DIR ckpt=$CKPT_DIR ladder=$LADDER"
echo "[launch] comet project=$COMET_PROJECT name=$RUN_NAME log=$LOG"

rc=1
while IFS= read -r rung; do
  read -r MICRO ACCUM <<< "$rung"
  echo "=== rung micro_tokens=$MICRO accum=$ACCUM (tokens/step $(( MICRO * ACCUM ))) ==="
  set +e
  "$PY" -u "$ROOT/instruct.py" \
    --data-dir "$DATA_DIR" --base "$BASE" --ckpt-dir "$CKPT_DIR" \
    --micro-tokens "$MICRO" --accum-steps "$ACCUM" \
    --checkpoint "$CHECKPOINT" --eval-every "$EVAL_EVERY" \
    --eval-batches "$EVAL_BATCHES" --comet-every "$COMET_EVERY" \
    --comet-layer-every "$COMET_LAYER_EVERY" \
    --comet-name "$RUN_NAME" ${MAX_STEPS:+--max-steps "$MAX_STEPS"} \
    2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  set -e
  if [[ $rc -eq 0 ]]; then
    echo "[launch] done: rung $MICRO x $ACCUM"
    break
  fi
  if grep -qiE "out of memory|CUDA error: out of memory|OutOfMemoryError" "$LOG"; then
    echo "[launch] OOM at micro_tokens=$MICRO — falling through the ladder" >&2
    continue
  fi
  echo "[launch] failed for a reason that is not OOM (rc=$rc); not retrying" >&2
  break
done <<< "$(echo "$LADDER" | tr '|' '\n')"

echo "[launch] exit rc=$rc log=$LOG"
exit $rc
