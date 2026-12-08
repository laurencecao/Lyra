#!/bin/bash
set -x
export NOPROXY="env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY"
python3 /tmp/get-pip.py --no-warn-script-location 2>&1 | tail -2
$NOPROXY python3 -m pip install -q --user virtualenv
$NOPROXY python3 -m virtualenv -q /root/lyra/.venv
$NOPROXY /root/lyra/.venv/bin/pip install -q --upgrade pip
$NOPROXY /root/lyra/.venv/bin/pip install "torch>=2.7" --index-url https://download.pytorch.org/whl/cu128
$NOPROXY /root/lyra/.venv/bin/pip install numpy datasets sentencepiece tqdm comet_ml
$NOPROXY /root/lyra/.venv/bin/python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())"
$NOPROXY /root/lyra/.venv/bin/python -c "print(torch.cuda.get_arch_list())" 2>/dev/null || $NOPROXY /root/lyra/.venv/bin/python -c "import torch;print(torch.cuda.get_arch_list())"
echo SETUP_DONE
