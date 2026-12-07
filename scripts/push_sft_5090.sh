#!/usr/bin/env bash
# Copy the SFT corpus (and the code that reads it) to the training host.
#
# Only these files travel: train.py is deliberately NOT in the list, because the
# pretraining run's Comet artifact is that exact file, and an rsync that touched
# it would make the two runs disagree about what was trained.
#
# tar over ssh, not rsync: the pod image has no rsync (code 127), and the corpus is
# ~100 MB, so a streamed tarball is both simpler and enough.
#
#   ./scripts/push_sft_5090.sh                 # code + corpus
#   CODE_ONLY=1 ./scripts/push_sft_5090.sh     # code only (corpus still building)
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
HOST="${HOST:-root@cpod-1ykoar1mtgrq-s1.podtcp.compshare.cn}"
PORT="${PORT:-25149}"
DEST="${DEST:-/root/lyra}"
DATA_SRC="${DATA_SRC:-$ROOT/datasets/sft}"
SSH="ssh -p $PORT -o BatchMode=yes $HOST"
# macOS tar writes LIBARCHIVE.xattr entries the pod's tar warns about on every file
export COPYFILE_DISABLE=1

echo "[push] $ROOT -> $HOST:$DEST"
tar czf - -C "$ROOT" instruct.py sft_data.py model.py data.py chat.py \
  | $SSH "tar xzf - -C $DEST"
tar czf - -C "$ROOT" scripts docs/sft.md \
  | $SSH "tar xzf - -C $DEST"

if [[ "${CODE_ONLY:-0}" != "1" ]]; then
  if [[ -n "${DATA_HOST:-}" ]]; then
    # corpus lives on the build box (160), not here: pipe it straight across so a
    # 100 MB corpus never has to touch the laptop
    REMOTE_DATA="${DATA_PATH:-/data/home/laurence/lyra-sft/datasets/sft}"
    echo "[push] corpus $DATA_HOST:$REMOTE_DATA -> $HOST:$DEST/datasets/sft"
    ssh -o BatchMode=yes "$DATA_HOST" "test -f $REMOTE_DATA/meta.json && tar czf - -C $REMOTE_DATA ." \
      | $SSH "mkdir -p $DEST/datasets/sft && tar xzf - -C $DEST/datasets/sft"
  else
    if [[ ! -f "$DATA_SRC/meta.json" ]]; then
      echo "[push] no corpus at $DATA_SRC (build it first, or set DATA_HOST)" >&2
      exit 2
    fi
    echo "[push] corpus: $(du -sh "$DATA_SRC" | cut -f1)"
    tar czf - -C "$DATA_SRC" . | $SSH "mkdir -p $DEST/datasets/sft && tar xzf - -C $DEST/datasets/sft"
  fi
fi

echo "[push] verifying on the host"
$SSH "cd $DEST && ls -la datasets/sft 2>/dev/null | head -8; \
  test -f datasets/sft/meta.json && ./.venv/bin/python -c 'import json;m=json.load(open(\"datasets/sft/meta.json\"));print(\"meta:\",m[\"train_examples\"],\"train /\",m[\"val_examples\"],\"val /\",m[\"train_tokens\"],\"tokens\")' || echo '[push] corpus not present yet'"
