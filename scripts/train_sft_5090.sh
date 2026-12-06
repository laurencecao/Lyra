#!/usr/bin/env bash
# SFT launch for a 32 GB card. micro-tokens 8192 in one batch (no accumulation),
# 8,192 tokens/step unchanged, full checkpointing kept because masked CE adds
# temporaries the pretrain loop does not have.
#
#   ./scripts/train_sft_5090.sh
#   ./scripts/train_sft_5090.sh --max-steps 50     # smoke
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
DATA_DIR="${DATA_DIR:-$ROOT/datasets/sft}"
BASE="${BASE:-$ROOT/checkpoints/pretrain/best.pt}"
CKPT_DIR="${CKPT_DIR:-$ROOT/checkpoints/instruct}"

exec "$PY" "$ROOT/instruct.py" \
  --hw 5090 \
  --data-dir "$DATA_DIR" \
  --base "$BASE" \
  --ckpt-dir "$CKPT_DIR" \
  --checkpoint full \
  --eval-every 200 \
  "$@"
