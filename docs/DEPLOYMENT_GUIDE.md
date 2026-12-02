# Deployment & Operations Guide

Commands below are strictly separated by physical machine.

---

## 1. Raspberry Pi 4B Rover (`Raspberry Pi SSH Terminal`)

```bash
cd /path/to/wind-turbine_crack-detection_model
chmod +x scripts/setup_raspberry_pi.sh
./scripts/setup_raspberry_pi.sh
# Edit .env: set ROVER_ESP32_IP, ROVER_HOST=0.0.0.0, ROVER_PORT=8000, ROVER_CONTROL_TOKEN=<secret>
.venv/bin/python rover_pi/server.py
```

Verify live endpoints on the Pi:
```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/api/v1/rover/status
# MJPEG live stream is at: http://<RASPBERRY_PI_IP>:8000/cam_feed
```

---

## 2. External GPU Machine (`External GPU Machine Terminal`)

### Step A — Environment Inspection & Setup
```bash
cd /path/to/wind-turbine_crack-detection_model
cp .env.example .env
# Edit .env: set STORAGE_ROOT=/mnt/ssd512/wind_turbine_inspection, ROVER_CAM_STREAM_URL=http://<RASPBERRY_PI_IP>:8000/cam_feed
chmod +x scripts/setup_gpu_machine.sh
./scripts/setup_gpu_machine.sh
```

### Step B — Full 10+ GB Real-World Dataset Download & Validation (512 GB SSD)
```bash
export PYTHONPATH=.
# Downloads full DTU Nordtank Mendeley (~2.84 GB), YOLO-WTB (~2.57 GB), WTB Surfaces High-Res (~7.02 GB), ILIAD, and DTU-annotations
.venv/bin/python -m datasets.acquire --storage-root "$STORAGE_ROOT" --sources iliad_wtb_damage dtu_nordtank_annotations dtu_nordtank_mendeley yolo_wtb_surface_mendeley wtb_surfaces_highres_mendeley --target-gb 10.0 --workers 8
.venv/bin/python -c "from pathlib import Path; from datasets.validator import validate_dataset_directory; validate_dataset_directory(Path('$STORAGE_ROOT/datasets/raw'), Path('$STORAGE_ROOT/datasets/validation_report.json'))"
```

Or run the all-in-one production scale-up orchestrator (acquire + validate + tile + train + evaluate + export + register in DB):
```bash
export PYTHONPATH=.
.venv/bin/python scripts/scale_up_pipeline.py --architecture blade_mask_rcnn --epochs 50 --image-size 640 --version v1.0.0-maskrcnn
```

### Step C — Train Brand-New Custom CV Models From Scratch (No Legacy Weights)
```bash
export PYTHONPATH=.
# 1. Instance Segmentation + Detection (Mask R-CNN with wide crack anchors)
.venv/bin/python -m ml.train \
  --dataset-root "$STORAGE_ROOT/datasets/raw" \
  --storage-root "$STORAGE_ROOT" \
  --architecture blade_mask_rcnn \
  --epochs 50 \
  --image-size 640 \
  --version v1.0.0-maskrcnn

# 2. Pixel-Level Attention-Residual U-Net (for hairline crack comparison)
.venv/bin/python -m ml.train \
  --dataset-root "$STORAGE_ROOT/datasets/raw" \
  --storage-root "$STORAGE_ROOT" \
  --architecture blade_crack_unet \
  --epochs 60 \
  --image-size 640 \
  --version v1.0.0-unet

# Independent Test Evaluation & ONNX/TorchScript/TensorRT Export
.venv/bin/python -m ml.evaluate \
  --weights "$STORAGE_ROOT/models/v1.0.0-maskrcnn/weights.pt" \
  --test-split "$STORAGE_ROOT/models/v1.0.0-maskrcnn/test_split.json" \
  --output-dir "$STORAGE_ROOT/models/v1.0.0-maskrcnn/eval"

.venv/bin/python -m ml.export \
  --weights "$STORAGE_ROOT/models/v1.0.0-maskrcnn/weights.pt" \
  --exports-dir "$STORAGE_ROOT/exports"
```

### Step D — Start Real-Time GPU Inference Microservice
```bash
export PYTHONPATH=.
# Set ACTIVE_MODEL_WEIGHTS=$STORAGE_ROOT/models/v1.0.0-maskrcnn/weights.pt in .env
.venv/bin/uvicorn inference_service.app:create_inference_app --factory --host 0.0.0.0 --port 8090
```

---

## 3. Windows Development Laptop (`Windows Laptop PowerShell`)

```powershell
cd D:\wind-turbine_crack-detection_model
.\scripts\setup_windows_laptop.ps1 -StorageRoot "D:\wind-turbine_crack-detection_model\ssd_storage"
# Edit .env: set ROVER_BASE_URL, ROVER_CAM_STREAM_URL, INFERENCE_SERVICE_URL, GEMINI_API_KEY, DEFAULT_ADMIN_USERNAME, DEFAULT_ADMIN_PASSWORD

$env:PYTHONPATH = "D:\wind-turbine_crack-detection_model"
.\.venv\Scripts\python.exe -m backend.main
```

Open the compiled industrial dashboard at `http://127.0.0.1:8080` (or Vite dev server `npm run dev` on port `5173`).
