#!/usr/bin/env bash
# Sweep batch x checkpointing on whatever GPU is installed and print the fastest
# row that fits. On a 32 GB card the grid defaults to 8/16/24/32; on 8 GB it stays
# at 2/4/8 like before.
#
#   ./scripts/bench.sh
#   ./scripts/bench.sh --bench-batches 16,24,32 --bench-steps 30
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
DATA_DIR="${DATA_DIR:-$ROOT/datasets/pretrain}"

exec "$PY" "$ROOT/train.py" --bench --data-dir "$DATA_DIR" --block-size 1024 "$@"
