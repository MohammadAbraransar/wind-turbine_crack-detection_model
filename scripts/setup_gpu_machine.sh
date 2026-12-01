#!/usr/bin/env bash
# Setup script for External GPU Machine (Training + Real-Time Inference)
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if [ ! -f ".env" ]; then
  echo "[error] Copy .env.example to .env and configure STORAGE_ROOT, ROVER_CAM_STREAM_URL, and compute settings first."
  exit 1
fi

python3 -m venv .venv
.venv/bin/pip install --upgrade pip

# Install CUDA-matched PyTorch first if NVIDIA GPU is present
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[info] NVIDIA GPU detected via nvidia-smi:"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
else
  echo "[warn] nvidia-smi not found; installing default PyTorch build."
  .venv/bin/pip install torch torchvision
fi

.venv/bin/pip install -r requirements-gpu.txt
.venv/bin/python scripts/verify_hardware.py
echo "[ok] External GPU environment verified."
