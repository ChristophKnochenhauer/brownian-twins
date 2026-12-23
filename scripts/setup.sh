#!/usr/bin/env bash
# One-time setup on a machine with NVIDIA GPUs: Python environment, GFDM code and pretrained
# models, FID assets, tests, and a short timing run.
#
# Usage: scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

GFDM_URL=https://github.com/GabrielNobis/gfdm
GFDM_COMMIT=e600d43df3f1611effd27d4d9354f547b9f9762f
MODELS_URL="https://drive.google.com/uc?id=1OySDmN2vXe5ox4egkxLR1qZuocIlAGz3"

command -v uv >/dev/null || {
    echo "uv is missing. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
}

echo "== Python environment"
uv sync

echo "== GFDM code"
if [ ! -f external/gfdm/diffusion/diffusion_lib.py ]; then
    git clone "$GFDM_URL" external/gfdm
    git -C external/gfdm checkout --quiet "$GFDM_COMMIT"
fi

echo "== Pretrained models"
if [ ! -f external/gfdm/runs/1299582_cifar10_H0.9_K2/model/ema_model-v5.pth ]; then
    mkdir -p external/gfdm/runs
    uvx gdown==5.2.0 "$MODELS_URL" -O external/gfdm/runs/pretrained_models.zip
    .venv/bin/python -m zipfile -e external/gfdm/runs/pretrained_models.zip external/gfdm/runs
fi

echo "== Tests"
.venv/bin/pytest -q -W ignore

echo "== GPUs"
.venv/bin/python - <<'PY'
import torch

print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
for i in range(torch.cuda.device_count()):
    name = torch.cuda.get_device_name(i)
    memory = torch.cuda.get_device_properties(i).total_memory / 2**30
    print(f"  GPU {i}: {name}, {memory:.0f} GB")
PY

echo "== FID assets"
.venv/bin/twins-fid --prepare

echo "== Timing run: 500 images with 50 steps on GPU 0"
mkdir -p results
rm -rf results/_timing
CUDA_VISIBLE_DEVICES=0 .venv/bin/twins-generate --run-id 1299582 --hurst 0.9 --num-aug 2 \
    --version v5 --sampler twin --coupled --steps 50 --n-samples 500 --out results/_timing |
    tee results/_timing.log
seconds=$(grep -oE 'in [0-9.]+s' results/_timing.log | grep -oE '[0-9.]+' | head -n 1)
rm -rf results/_timing results/_timing.log
# A full run has 100 batches of 1000 steps, that is 2000 times the work of the timing run.
awk -v s="$seconds" 'BEGIN {
    printf "Estimated duration of one run with 50 000 images and 1000 steps: %.1f hours per GPU\n",
        s * 2000 / 3600
}'
echo "Setup complete."
