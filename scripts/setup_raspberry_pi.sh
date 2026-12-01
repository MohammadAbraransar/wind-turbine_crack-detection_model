#!/usr/bin/env bash
# Setup script for Raspberry Pi 4B Rover (Preserved Camera, Gimbal, ESP32)
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

sudo apt-get update
sudo apt-get install -y python3-picamera2 python3-libcamera python3-venv i2c-tools

python3 -m venv .venv --system-site-packages
.venv/bin/pip install -r requirements-pi.txt

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "[action] Edit .env and set ROVER_ESP32_IP (e.g. 192.168.4.1) before launching rover_pi/server.py."
fi

echo "[ok] Raspberry Pi setup complete. Start rover server with: .venv/bin/python rover_pi/server.py"
