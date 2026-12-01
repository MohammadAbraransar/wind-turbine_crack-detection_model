# ==============================================================================
# Wind Turbine Blade Inspection System — Full System Architecture (Phase 1)
# ==============================================================================

## 1. Distributed Hardware & Software Topology

The system splits responsibilities cleanly across four physical tiers so that
latency-critical rover control stays deterministic on the Raspberry Pi, heavy
deep-learning training and live video inference execute on the External GPU
machine, and the 4 GB RAM Windows laptop acts as the lightweight dashboard,
data management, and orchestration client.

```
+-----------------------------------------------------------------------------+
|  TIER 1: RASPBERRY PI 4B ROVER (rover_pi/)                                  |
|  - Arducam (~64MP) via Picamera2 -> MJPEG Stream (GET /cam_feed)            |
|  - PCA9685 I2C Gimbal Pan/Tilt (GET /gimbal/move, POST /api/v1/gimbal/move) |
|  - ESP32 Motor Relay (GET /rover/start|stop -> HTTP ESP32)                  |
|  - Health & Telemetry API (GET /health, /api/v1/rover/status)               |
|  - STRICT ISOLATION: Zero dependency on GPU, DB, or LLM services            |
+-------------------------------+---------------------------------------------+
                                | Local Wi-Fi / LAN (MJPEG + REST)
                                v
+-----------------------------------------------------------------------------+
|  TIER 2: EXTERNAL GPU MACHINE (ml/ + inference_service/)                    |
|  - Hardware Auto-Probe (CUDA GPU, VRAM, AMP, CPU, RAM, Disk)                |
|  - Custom PyTorch Training Pipeline (NO pre-existing crack weights)         |
|  - Independent Model Evaluator + ONNX/TorchScript Exporter                  |
|  - Real-Time Stream Consumer (bounded queue, latest-frame priority)         |
|  - Multi-Frame Defect Tracker (IoU + Centroid IDs) & Severity Scorer        |
|  - Dual Stream Server (Raw Feed + AI Overlay Feed + WebSocket Detections)   |
+-------------------------------+---------------------------------------------+
                                | LAN / HTTPS / REST + WS
                                v
+-----------------------------------------------------------------------------+
|  TIER 3: BACKEND, DATABASE, NLP/RAG & DASHBOARD (backend/ + nlp_rag/ + ui)  |
|  - FastAPI Backend (REST v1 + WebSockets + JWT/RBAC + Audit Logs)           |
|  - SQLAlchemy + Alembic (SQLite single-node or PostgreSQL multi-user)       |
|  - Hybrid RAG Assistant (BM25 + Vector Index + DB Tool Calling + Citations) |
|  - PDF Inspection Report Generator (ReportLab + real captured/overlay imgs) |
|  - Dark Industrial React + Vite Dashboard (No hardcoded/fake metrics)       |
+-------------------------------+---------------------------------------------+
                                | Configured STORAGE_ROOT
                                v
+-----------------------------------------------------------------------------+
|  TIER 4: EXTERNAL 512 GB SSD (storage/)                                     |
|  - datasets/{raw,processed,annotated,splits,augmented}                      |
|  - checkpoints/ | models/ | exports/ | inspections/ | reports/ | backups/   |
|  - Safe disconnect detection, write probes, non-destructive preservation    |
+-----------------------------------------------------------------------------+
```

## 2. Zero-Hardcoding Configuration Contract

Every IP address, port, stream URL, filesystem path, model path, database DSN,
GPU device selector, and LLM credential is loaded through `config/settings.py`
(`pydantic_settings.BaseSettings`). Startup fails fast with a descriptive
`ConfigurationError` if required keys (`STORAGE_ROOT`, `DATABASE_URL`,
`JWT_SECRET_KEY`) are absent.

## 3. Canonical Defect Taxonomy (7 Classes)

1. `crack` (ID 0) — Structural or surface blade cracks
2. `delamination` (ID 1) — Composite layer separation / blistering
3. `leading_edge_erosion` (ID 2) — Pitting/wear along the leading edge
4. `trailing_edge_damage` (ID 3) — Splitting/chipping along the trailing edge
5. `surface_scratches` (ID 4) — Shallow gelcoat abrasion / scratches
6. `other_visible_damage` (ID 5) — Burn marks, lightning pits, missing vortex generators
7. `healthy_surface` (ID 6) — Intact composite blade surface (negative/background verification)

## 4. Safety & Reliability Guarantees

- **Rover Safety Isolation:** `/rover/start`, `/rover/stop`, and `/gimbal/move`
  remain self-contained in `rover_pi/server.py`. Failures in the GPU inference
  node, FastAPI backend, SQLite/PostgreSQL DB, or Gemini API cannot trigger
  motor commands or block emergency stops.
- **No Fabricated Telemetry:** If the Rover, GPU node, SSD, or LLM API is
  unreachable, system monitoring endpoints explicitly return `status: "UNAVAILABLE"`
  and `null` metrics rather than placeholder numbers.
- **Preliminary Severity Disclaimer:** All automated severity labels (`Low`,
  `Medium`, `High`, `Critical`) are preliminary visual triage indicators only
  and require certified wind-turbine inspector review.
