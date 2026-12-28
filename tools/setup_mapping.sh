#!/usr/bin/env bash
# One-time setup for mapping a street: .venv-mapping, a second environment for bundle adjustment (.venv-ba), and every model.
#   bash tools/setup_mapping.sh        about 20 GB of downloads; Linux with an NVIDIA GPU (12 GB or more)
# TORCH_INDEX  another PyTorch build, e.g. https://download.pytorch.org/whl/cu128 for RTX 50 cards
set -euo pipefail
cd "$(dirname "$0")/.."
ENV=.venv-mapping
BA=.venv-ba

for tool in git curl ffmpeg ffprobe nvidia-smi; do
  command -v "$tool" >/dev/null || { echo "Please install '$tool' first (Ubuntu: sudo apt install git curl ffmpeg; nvidia-smi comes with the NVIDIA driver)"; exit 1; }
done

if command -v uv >/dev/null; then
  create() { [ -d "$1" ] || uv venv --python 3.12 "$1"; }
  install() { local env=$1; shift; uv pip install --python "$env/bin/python" "$@"; }
elif command -v python3.12 >/dev/null; then
  create() { [ -d "$1" ] || python3.12 -m venv "$1"; }
  install() { local env=$1; shift; "$env/bin/python" -m pip install "$@"; }
else
  echo "Python 3.12 is needed. The easiest way is uv, which fetches it for you: https://docs.astral.sh/uv/getting-started/installation/"; exit 1
fi

create "$ENV"
if [ -n "${TORCH_INDEX:-}" ]; then
  install "$ENV" torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url "$TORCH_INDEX"
fi
install "$ENV" -r requirements/mapping.txt
create "$BA"
install "$BA" -r requirements/mapping_ba.txt

CKPT=experiments/selfteach/autocompass_v2/best.pt
if [ ! -s "$CKPT" ]; then
  mkdir -p "$(dirname "$CKPT")"
  curl -fL --retry 3 https://github.com/kieran514/cornerstone/releases/latest/download/cornerstone_compass_v2.pt -o "$CKPT.part"
  mv "$CKPT.part" "$CKPT"
fi

"$ENV/bin/python" tools/check_mapping.py --download
echo
echo "Ready. In each new terminal: source $ENV/bin/activate"
