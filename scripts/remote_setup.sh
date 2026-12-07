#!/usr/bin/env bash
# Runs on the GPU box (aws.sh up sends it). Installs Laya in ~/laya-env and checks the GPU.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
if ! python3 -m venv --help >/dev/null 2>&1 || ! dpkg -s python3-venv >/dev/null 2>&1; then
  sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv python3-pip >/dev/null
fi
[ -d ~/laya-env ] || python3 -m venv ~/laya-env
~/laya-env/bin/pip install -q --upgrade pip
~/laya-env/bin/pip install -q laya numpy
~/laya-env/bin/python - <<'PY'
import torch, laya
ok = torch.cuda.is_available()
print("laya", getattr(laya, "__version__", "?"), "| torch", torch.__version__,
      "| GPU:", torch.cuda.get_device_name(0) if ok else "NONE (training will be slow)")
PY
# Fetch the base model once, so the first run does not wait on the download.
~/laya-env/bin/python -c "import laya; laya.load('english')" >/dev/null 2>&1 && echo "base model cached" || echo "base model will download on first use"
