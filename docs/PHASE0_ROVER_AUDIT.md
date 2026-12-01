# Phase 0 — Existing Rover Source-Code Audit Report

**Audit Date:** 2026-12-01  
**Audited Source Artifact:** [rover_app.py](file:///D:/wind-turbine_crack-detection_model/rover_original/rover_app.py) (provided verbatim by user; preserved untouched as baseline)

---

## 1. Existing Architecture Summary

The existing Rover software is a **single-file Python Flask application** (`rover_app.py`, ~781 lines) designed to run on the Raspberry Pi 4 Model B. It combines:

1. **Camera Capture & MJPEG Streaming** (`picamera2` + `libcamera` + `MJPEGEncoder`)
2. **2-Axis Gimbal Servo Control** (`adafruit_pca9685` over I2C)
3. **Motor Drive Command Relay** (HTTP GET proxy to an ESP32 over Wi-Fi)
4. **Embedded Web Command Center** (inline HTML/CSS/JS raw string `PAGE_HTML`)

```
[Browser Client] <--- HTTP :8000 (HTML + MJPEG /cam_feed) ---> [Raspberry Pi Flask App]
                                                                    |-- I2C 0x40 --> PCA9685 (Pan Ch0, Tilt Ch1)
                                                                    |-- CSI      --> Arducam via Picamera2
                                                                    |-- HTTP :80 --> ESP32 (192.168.4.1 /start, /stop)
```

---

## 2. Hardware Inventory (Verified from Source vs. Prompt Inventory)

| Hardware Component | Status in Source Code | Exact Implementation Details |
|---|---|---|
| **Raspberry Pi 4 Model B** | Verified target | Uses `board.SCL` / `board.SDA`, `picamera2`, `libcamera`, Flask bound to `0.0.0.0:8000` |
| **Arducam Camera (~64 MP)** | Verified via `picamera2` | Configured at `(640, 480)` video mode, continuous autofocus `AfModeEnum.Continuous`, `MJPEGEncoder` |
| **PCA9685 PWM Controller** | Verified | I2C address `0x40`, `pwm.frequency = 50` Hz, `SERVOMIN=110`, `SERVOMAX=510`, `STEP=5` |
| **Camera Gimbal (Pan/Tilt)** | Verified | `PAN_CHANNEL = 0`, `TILT_CHANNEL = 1`, bounds `[0, 180]`, default `(90, 90)` |
| **ESP32 Motor Controller** | Verified via HTTP relay | `ESP32_IP = "192.168.4.1"`, HTTP GET `/start?dir=<key>` and `/stop`, `timeout=0.3`s |
| **LEDs** | **NOT present in code** | No GPIO, PWM channel, or API route controls LEDs in the provided source code. Must be added as an optional configurable module without breaking existing channels. |
| **500 RPM Motors / Drivers** | Indirect (on ESP32) | Controlled downstream by ESP32 firmware receiving `w/s/a/d/q/e` and `/stop`. |

---

## 3. Actual Camera Endpoint & Stream Configuration

- **Endpoint:** `GET /cam_feed`
- **Full Stream URL Pattern:** `http://<RASPBERRY_PI_HOST>:8000/cam_feed` (discovered directly from `<img src="/cam_feed">` and `app.run(host='0.0.0.0', port=8000, threaded=True)`).
- **MIME Type:** `multipart/x-mixed-replace; boundary=frame`
- **Frame Format:** JPEG (`Content-Type: image/jpeg`) encoded by `picamera2.encoders.MJPEGEncoder()`.
- **Resolution:** `640 x 480` (`picam2.create_video_configuration(main={"size": (640, 480)})`).
- **Autofocus:** `picam2.set_controls({"AfMode": libcontrols.AfModeEnum.Continuous})`.
- **Thread Sync:** `StreamingOutput(io.BufferedIOBase)` with `threading.Condition()`.

---

## 4. API Endpoint Inventory

| Method | Route | Query Params | Downstream Action | Responses |
|---|---|---|---|---|
| `GET` | `/` | None | Serves `PAGE_HTML` inline web dashboard | `200 text/html` |
| `GET` | `/cam_feed` | None | Streams live MJPEG frames from `cam_output` | `200 multipart/x-mixed-replace` |
| `GET` | `/gimbal/move` | `dir` in `{pan_left, pan_right, tilt_up, tilt_down, center}` | Adjusts `pan_angle` / `tilt_angle` by `±5°` on PCA9685 Ch0/Ch1 | `200 "pan=X tilt=Y"`, `400 "bad dir"` |
| `GET` | `/rover/start` | `dir` in `{w, s, a, d, q, e}` | Proxies `GET http://192.168.4.1/start?dir=...` (`timeout=0.3`) | `200 "ok"`, `400 "bad dir"`, `502` |
| `GET` | `/rover/stop` | None | Proxies `GET http://192.168.4.1/stop` (`timeout=0.3`) | `200 "ok"`, `502` |

---

## 5. Dependency Inventory (Extracted from Imports)

- `Flask` (`flask`)
- `requests`
- `picamera2` (`Picamera2`, `MJPEGEncoder`, `FileOutput`) — Raspberry Pi OS / libcamera system package
- `libcamera` (`controls`) — Raspberry Pi OS system package
- `adafruit-blinka` (`board`, `busio`)
- `adafruit-circuitpython-pca9685` (`PCA9685`)

---

## 6. Problems & Risks Identified

1. **Hardcoded Network & Hardware Parameters:** `ESP32_IP = "192.168.4.1"`, port `8000`, `(640, 480)` camera resolution, I2C `0x40`, servo pulse range `110..510`, and channel numbers `0, 1` are hardcoded.
2. **Missing Health & Telemetry APIs:** No `/health`, `/api/v1/status`, `/api/v1/camera/info`, or `/api/v1/gimbal/status` endpoints exist for the external GPU inference server or industrial dashboard to verify camera/ESP32/Pi health.
3. **No Authentication / Access Control:** Anyone on the local network can invoke `/rover/start`, `/rover/stop`, or `/gimbal/move`.
4. **GET Requests for Mutating Hardware Commands:** `/rover/start`, `/rover/stop`, and `/gimbal/move` use `GET`, exposing them to accidental prefetching or CSRF. *(Note: Preserved for backward compatibility with existing frontend/clients, while adding secure POST `/api/v1/...` equivalents).*
5. **Stream Generator Edge Cases:**
   - `cam_frame_generator()` calls `condition.wait()` without timeout and without checking `if frame is None`, which can raise `TypeError: can't concat NoneType to bytes` on spurious wakeups or hang forever if camera capture stalls.
   - No FPS counter, frame timestamp, or stream client count tracking.
6. **Per-Request TCP Overhead for Motor Keep-Alive:** `requests.get()` creates a new socket every 300ms instead of reusing a `requests.Session()`.
7. **No Graceful Shutdown / Cleanup:** Pressing Ctrl+C leaves `picam2` recording and `PCA9685` channels energized without `atexit`/signal cleanup.
8. **Inline Frontend Coupled to Offline-Breaking Google Fonts:** `PAGE_HTML` loads `fonts.googleapis.com`, which stalls/fails when connected to an isolated Rover Wi-Fi AP (`192.168.4.x`).
9. **No LED Control Implementation:** LEDs listed in the hardware inventory have no driver or route in `rover_app.py`.
10. **No Snapshot / High-Res Capture Endpoint:** Live video uses `640x480`, whereas the Arducam 64 MP sensor supports high-res still capture or configurable stream resolution for detailed blade crack inspection.

---

## 7. Preservation & Integration Strategy

### Preserved Working Functionality (100% Backward Compatible)
- `GET /cam_feed` MJPEG stream (unchanged format and boundary).
- `GET /gimbal/move?dir=...` behavior, step size, clamping `[0, 180]`, and PCA9685 duty math.
- `GET /rover/start?dir=...` and `GET /rover/stop` behavior and ESP32 query contract.
- `GET /` original Rover Command Center UI remains accessible.
- **Strict Safety Isolation:** Motor drive (`/rover/start`, `/rover/stop`) and gimbal control execute directly on the Raspberry Pi/ESP32 path with zero dependency on the external GPU inference service, backend database, or NLP/LLM services.

### Required Modifications (Raspberry Pi Side — `rover_pi/`)
- Extract configuration into environment variables (`.env` / `ROVER_*` settings) with startup validation.
- Fix `cam_frame_generator()` `None` guard + wait timeout + frame counter/FPS telemetry.
- Reuse `requests.Session()` for ESP32 communication and add non-blocking ESP32 reachability probe.
- Add read-only telemetry/health endpoints (`/health`, `/api/v1/rover/status`, `/api/v1/camera/snapshot`) and optional configurable LED controller (`PCA9685` channel or GPIO) disabled safely unless configured.
- Add graceful shutdown cleanup (`picam2.stop_recording()`, `picam2.stop()`, `pwm.deinit()`).

### New Modular System Components (Offloaded from Raspberry Pi)
- `config/` — Centralized validated `pydantic-settings` configuration (zero hardcoding).
- `datasets/` — Real-world wind turbine blade dataset acquisition, manifest, validation, annotation tools, preprocessing, and leak-free grouped splitting.
- `ml/` — External GPU hardware detector, brand-new PyTorch computer vision training/evaluation/export pipeline (no pre-existing crack weights).
- `inference_service/` — Connects to `ROVER_CAM_STREAM_URL`, performs bounded latest-frame GPU inference, multi-frame IoU defect tracking, preliminary severity scoring, and exposes original + annotated dual streams.
- `nlp_rag/` — Grounded wind turbine inspection RAG assistant with hybrid retrieval, SQL DB tool calling, citation verification, and evaluation suite.
- `backend/` — FastAPI + SQLAlchemy/Alembic database + RBAC auth + monitoring + analytics + PDF reporting APIs.
- `dashboard/` — Modern dark industrial React + Vite frontend consuming real backend APIs.
