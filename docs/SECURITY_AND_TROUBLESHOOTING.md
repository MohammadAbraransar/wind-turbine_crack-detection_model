# Security Architecture & Troubleshooting Guide

## Security Controls
1. **Zero Committed Secrets:** `.env` is gitignored; `.env.example` contains placeholders only.
2. **Startup Validation:** `config/settings.py` fails fast on missing `STORAGE_ROOT`, `DATABASE_URL`, or `JWT_SECRET_KEY`.
3. **RBAC & JWT Authentication:** Protected APIs (`POST /api/v1/inspections`, defect logging, model registration, rover proxy routes) require Bearer JWT tokens issued by `POST /api/v1/auth/login` with bcrypt password hashing and role checks (`admin`, `inspector`, `viewer`).
4. **Audit Logging:** Authentication attempts, inspection mutations, model registrations, and rover commands are persisted to `audit_logs`.
5. **Rover Safety Isolation:** `rover_pi/server.py` runs independently of GPU inference, SQLite/PostgreSQL, and Gemini API. An AI/network crash cannot actuate motors or block `/rover/stop`.
6. **Optional Rover Token:** Set `ROVER_CONTROL_TOKEN` in `.env` on both the Raspberry Pi and Backend so drive/gimbal endpoints reject unauthorized LAN callers.

## Troubleshooting
- **Missing config error at startup:** Copy `.env.example` to `.env` and populate `STORAGE_ROOT`, `DATABASE_URL`, and `JWT_SECRET_KEY`.
- **`DISCONNECTED` SSD alert:** Verify the external 512 GB SSD mount letter/path matches `STORAGE_ROOT`; raw datasets are never auto-deleted on disconnect.
- **`esp32 unreachable (502)`:** Confirm the Raspberry Pi is connected to the ESP32 AP/network and `ROVER_ESP32_IP` in `.env` matches the ESP32 IP.
- **`UNAVAILABLE` GPU / Inference in dashboard:** Ensure `INFERENCE_SERVICE_URL` points to the External GPU Machine running `uvicorn inference_service.app:create_inference_app --factory`.
- **NLP assistant uses `deterministic_grounded_engine`:** Set `LLM_PROVIDER=gemini` and a valid `GEMINI_API_KEY` in `.env`; until then, responses are synthesized deterministically from verified SQL facts and retrieved KB chunks without hallucination.
