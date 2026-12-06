#!/usr/bin/env bash
# Build the pretraining corpus the way the guide describes it: walk the three
# sources in order, stop at the token budget.
#
#   ./scripts/build_data.sh                      # 6.4B tokens (the trained run)
#   TOKENS=2e8 ./scripts/build_data.sh           # small smoke corpus
#   DATA_DIR=/data/lyra/datasets/pretrain ./scripts/build_data.sh
#   PARQUET_DIR=/data/lyra/parquet ./scripts/build_data.sh   # pre-fetched shards
#
# Two source modes:
#   default        stream the Hub (datasets streaming). Portable, but on hf-mirror
#                  a stream only moves ~0.5-0.9 MB/s because every read is a range
#                  request; that is the difference between 15 h and 1 h.
#   PARQUET_DIR    read shards fetched by scripts/fetch_parquet.py (aria2, 8 conns
#                  per file, measured 26-75 MB/s). Same order and byte-identical
#                  output -- it is the same parquet, just local.
#
# Progress is crash-safe in both modes: rerun the same command and it resumes from
# pretrain_state.json. Partial output is truncated to the last saved count.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
DATA_DIR="${DATA_DIR:-$ROOT/datasets/pretrain}"
TOKENS="${TOKENS:-6.4e9}"
VOCAB="${VOCAB:-16384}"

# huggingface.co is unreachable from some clusters; the mirror is a drop-in.
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$ROOT/../hf_cache}"
export TOKENIZERS_PARALLELISM=false

mkdir -p "$DATA_DIR" "$(dirname "$HF_HOME")"
echo "[data] out=$DATA_DIR tokens=$TOKENS vocab=$VOCAB endpoint=$HF_ENDPOINT"
echo "[data] rerun-safe: progress lives in $DATA_DIR/pretrain_state.json"

EXTRA=()
if [[ -n "${PARQUET_DIR:-}" ]]; then
  EXTRA+=(--local-dir "$PARQUET_DIR")
  echo "[data] shards=$PARQUET_DIR (local parquet; fetch_parquet.py fills it)"
fi

# -u matters: without it the log stays empty for minutes and looks hung.
exec "$PY" -u "$ROOT/data.py" --out "$DATA_DIR" --tokens "$TOKENS" --vocab-size "$VOCAB" "${EXTRA[@]}" "$@"
