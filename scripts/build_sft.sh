#!/usr/bin/env bash
# Build the SFT corpus. Same shape as the pretraining build: stream, cap, stop --
# the per-source caps in sft_data.py (30k tulu3, 9k dailydialog, ...) are the budget,
# so there is nothing to pre-download either.
#
#   ./scripts/build_sft.sh
#   ./scripts/build_sft.sh --weight lyra=8 --strip-emphasis
#
# Needs the pretraining tokenizer: run build_data.sh first (at least until
# datasets/pretrain/tok.model exists).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
PRETRAIN="${PRETRAIN:-$ROOT/datasets/pretrain}"
OUT="${OUT:-$ROOT/datasets/sft}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$ROOT/../hf_cache}"

mkdir -p "$OUT"
echo "[sft] out=$OUT pretrain=$PRETRAIN"
exec "$PY" -u "$ROOT/sft_data.py" --out "$OUT" --pretrain-dir "$PRETRAIN" "$@"
