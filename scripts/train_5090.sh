#!/usr/bin/env bash
# Pretraining launch for a 32 GB card (RTX 5090). The knobs are the ones the
# benchmark picked: micro-batch 32, no gradient accumulation, tokens/step 32,768
# (unchanged), so the LR stays at the 3060 Ti value.
#
#   ./scripts/train_5090.sh                    # full 6.4B-token run
#   ./scripts/train_5090.sh --tokens 2e8       # smoke
#   ./scripts/train_5090.sh --batch-size 16    # explicit flag still wins over --hw
#
# Do not raise --block-size to grow the batch: 16,384 tokens/sequence changes what
# the model sees per step, not just how fast the GPU runs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
DATA_DIR="${DATA_DIR:-$ROOT/datasets/pretrain}"
CKPT_DIR="${CKPT_DIR:-$ROOT/checkpoints/pretrain}"

exec "$PY" "$ROOT/train.py" \
  --hw 5090 \
  --data-dir "$DATA_DIR" \
  --ckpt-dir "$CKPT_DIR" \
  --block-size 1024 \
  --checkpoint selective \
  --eval-batches 8 \
  --log-every 20 \
  "$@"
