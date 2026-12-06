#!/usr/bin/env bash
# Build the venv the trainer runs in. Idempotent; safe to re-run after a wheel change.
#
#   ./scripts/setup_env.sh                       # cu128 wheels from download.pytorch.org
#   TORCH_INDEX=... ./scripts/setup_env.sh       # another wheel index
#   PYTHON=python3.12 VENV=/opt/lyra/venv ./scripts/setup_env.sh
#
# RTX 50 (sm_120) needs torch >= 2.7 built against CUDA 12.8 or newer. A cu121 wheel
# installs cleanly and then fails at the first matmul with "no kernel image".
#
# On hosts that export HTTP(S)_PROXY (compshare pods do), run this with the proxy
# unset: the wheel hosts are faster direct and the proxy returns 403 for some
# mirrors.  env -u http_proxy -u https_proxy ./scripts/setup_env.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VENV="${VENV:-$ROOT/.venv}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

echo "[setup] venv $VENV  python $PYTHON"
# Container images (compshare, most slim CUDA bases) ship python3 without
# python3-venv/ensurepip: the stdlib venv exits non-zero there. virtualenv
# carries its own seeder, so it works where ensurepip is absent.
if ! "$PYTHON" -m venv "$VENV" 2>/dev/null; then
  echo "[setup] stdlib venv unavailable; bootstrapping virtualenv"
  "$PYTHON" -m pip --version >/dev/null 2>&1 || \
    curl -sL https://bootstrap.pypa.io/get-pip.py | "$PYTHON" - --no-warn-script-location
  "$PYTHON" -m pip install -q --user virtualenv
  "$PYTHON" -m virtualenv -q "$VENV"
fi
"$VENV/bin/python" -m pip install -q --upgrade pip

echo "[setup] torch from $TORCH_INDEX"
if ! "$VENV/bin/python" -m pip install -q "torch>=2.7" --index-url "$TORCH_INDEX" --extra-index-url "$PIP_INDEX"; then
  echo "[setup] pinned index failed, falling back to $PIP_INDEX (wheel may be a different CUDA build)"
  "$VENV/bin/python" -m pip install -q "torch>=2.7" --index-url "$PIP_INDEX"
fi

"$VENV/bin/python" -m pip install -q --index-url "$PIP_INDEX" \
  numpy datasets sentencepiece tqdm comet_ml

echo "[setup] installed:"
"$VENV/bin/python" -c "import torch; print('  torch', torch.__version__, 'cu' + str(torch.version.cuda))"
echo "[setup] running doctor.py (a failure here is the point of the script)"
"$VENV/bin/python" "$ROOT/scripts/doctor.py"
