# Next-Generation AI Wind Turbine Blade Inspection System

A production-engineered, modular wind turbine blade inspection platform extending an existing **Raspberry Pi 4B + ESP32 + Arducam + PCA9685 Rover** with a **brand-new custom PyTorch computer vision pipeline**, **real-time GPU inference & multi-frame tracking**, **hybrid RAG inspection intelligence**, **SQLite/PostgreSQL persistence**, **PDF reporting**, and a **dark industrial React dashboard**.

> **Zero Legacy Weights Policy:** No previous crack-detection model or weights are imported, fine-tuned, or wrapped. All vision architectures (`BladeMaskRCNN`, `BladeCrackUNet`, `BladeFasterRCNN`) initialize from scratch (`weights=None`) and train strictly on newly acquired, validated wind turbine blade datasets.

---

## System Architecture

```
[Raspberry Pi 4B Rover] --(MJPEG /cam_feed + Telemetry)--> [External GPU Inference Node]
   |-- Arducam (Picamera2 Continuous AF)                       |-- Bounded Latest-Frame Queue
   |-- PCA9685 Pan/Tilt Gimbal                                 |-- Custom PyTorch / ONNX Model
   |-- ESP32 Drive Relay (Isolated Safety)                     |-- IoU Defect Tracker + Severity Triage
                                                                        |
[512 GB External SSD] <---(Datasets, Models, Reports, DB)---> [FastAPI Backend + Hybrid RAG + React UI]
```

## Directory Structure

- `rover_original/` — Untouched verbatim baseline of the original Rover code (`rover_app.py`).
- `rover_pi/` — Updated, backward-compatible Raspberry Pi Rover server with zero hardcoding, persistent ESP32 HTTP session, stream safety fixes, and health/telemetry APIs.
- `config/` — Centralized `pydantic-settings` configuration with fail-fast startup validation.
- `storage/` — External 512 GB SSD manager, health/disconnect monitor, and non-destructive backup utilities.
- `datasets/` — Verified real-world dataset catalog (`catalog.py`), downloader (`acquire.py`), integrity/hash+pHash dedup validator (`validator.py`), CVAT/COCO/YOLO converters (`annotations.py`), and leakage-free grouped splitter (`preprocess.py`).
- `ml/` — Runtime GPU/CPU auto-config (`hardware.py`), custom from-scratch architectures (`models.py`), training loop (`train.py`), independent evaluator (`evaluate.py`), and ONNX/TorchScript/TensorRT exporter (`export.py`).
- `inference_service/` — Live MJPEG stream consumer, multi-frame IoU defect tracker, preliminary severity triage, and dual-feed FastAPI microservice.
- `nlp_rag/` — Verified engineering knowledge base, BM25+TF-IDF hybrid retriever, SQL-backed grounded RAG assistant, and automated RAG evaluation suite.
- `backend/` — FastAPI REST v1 APIs, SQLAlchemy ORM + Alembic migrations, JWT/RBAC security, and audit logging.
- `reporting/` — ReportLab PDF inspection report generator from real database records & captured frames.
- `dashboard/` — React + Vite dark industrial UI (compiled to `dashboard/dist/`).
- `tests/` — Automated pytest suite covering config, storage, datasets, ML, inference, rover isolation, APIs, RAG, and PDF generation.
- `docs/` — [Phase 0 Audit](docs/PHASE0_ROVER_AUDIT.md), [Architecture](docs/ARCHITECTURE.md), [Deployment Guide](docs/DEPLOYMENT_GUIDE.md), and [Security & Troubleshooting](docs/SECURITY_AND_TROUBLESHOOTING.md).

## Quick Verification (Windows Laptop)

See [Deployment Guide](docs/DEPLOYMENT_GUIDE.md) for machine-separated setup commands across **Raspberry Pi**, **External GPU Machine**, and **Windows Laptop**.
