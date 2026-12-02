"""Standalone FastAPI Real-Time GPU/CPU Inference Microservice (Phase 7 + Production Scale)."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Iterator, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from config.settings import AppSettings, get_settings
from inference_service.engine import LiveStreamInferencePipeline, ModelPredictor
from ml.hardware import detect_compute_profile


def _load_predictor(weights_str: str, settings: AppSettings) -> Optional[ModelPredictor]:
    w_str = weights_str.strip()
    if not w_str:
        return None
    wp = Path(w_str)
    if not wp.is_absolute():
        wp = settings.STORAGE_ROOT / "models" / wp
    if wp.is_file():
        return ModelPredictor(
            weights_path=wp,
            conf_threshold=settings.INFERENCE_CONFIDENCE_THRESHOLD,
            requested_device=settings.COMPUTE_DEVICE,
        )
    return None


def create_inference_app(settings_override: Optional[AppSettings] = None) -> FastAPI:
    settings = settings_override or get_settings()
    app = FastAPI(title="Wind Turbine Blade Inference Service", version="1.1.0")

    predictor = _load_predictor(settings.ACTIVE_MODEL_WEIGHTS, settings)
    pipeline = LiveStreamInferencePipeline(
        stream_url=settings.ROVER_CAM_STREAM_URL,
        predictor=predictor,
        queue_maxsize=settings.INFERENCE_QUEUE_MAXSIZE,
        tracker_iou=settings.TRACKER_IOU_THRESHOLD,
        tracker_max_missed=settings.TRACKER_MAX_MISSED_FRAMES,
    )
    app.state.pipeline = pipeline
    app.state.predictor = predictor

    def _require_api_key(x_inference_key: Optional[str] = Header(default=None)) -> None:
        if settings.INFERENCE_API_KEY and x_inference_key != settings.INFERENCE_API_KEY:
            raise HTTPException(status_code=401, detail="Invalid or missing X-Inference-Key header.")

    @app.get("/health")
    def health():
        prof = detect_compute_profile(settings.COMPUTE_DEVICE)
        return {
            "status": "ok",
            "model_loaded": app.state.predictor is not None,
            "model_version": app.state.predictor.model_version if app.state.predictor else None,
            "stream_url": settings.ROVER_CAM_STREAM_URL,
            "stream_connection": pipeline.connection_status,
            "compute_profile": prof.to_dict(),
        }

    @app.post("/model/reload", dependencies=[Depends(_require_api_key)])
    def reload_model(weights_path: str):
        loaded = _load_predictor(weights_path, settings)
        if loaded is None:
            raise HTTPException(status_code=404, detail=f"Model weights not found at '{weights_path}'.")
        app.state.predictor = loaded
        pipeline.predictor = loaded
        return {"status": "reloaded", "model_version": loaded.model_version, "architecture": loaded.architecture}

    @app.post("/predict", dependencies=[Depends(_require_api_key)])
    async def predict_frame(file: UploadFile = File(...)):
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image payload.")
        try:
            res = pipeline.process_single_jpeg(raw_bytes, fps=0.0)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "model_version": app.state.predictor.model_version if app.state.predictor else None,
            "detections": res["detections"],
            "inference_latency_ms": res["inference_latency_ms"],
            "timestamp": res["timestamp"],
            "annotated_jpeg_b64": base64.b64encode(res["annotated_jpeg"]).decode("ascii"),
        }

    @app.post("/stream/start", dependencies=[Depends(_require_api_key)])
    def start_stream():
        if not settings.ROVER_CAM_STREAM_URL or "<" in settings.ROVER_CAM_STREAM_URL:
            raise HTTPException(status_code=400, detail="ROVER_CAM_STREAM_URL is not configured.")
        pipeline.start()
        return {"status": "started", "stream_url": settings.ROVER_CAM_STREAM_URL}

    @app.post("/stream/stop", dependencies=[Depends(_require_api_key)])
    def stop_stream():
        pipeline.stop()
        return {"status": "stopped"}

    @app.get("/telemetry")
    def telemetry():
        return JSONResponse(pipeline.latest_telemetry)

    def _mjpeg_gen(kind: str) -> Iterator[bytes]:
        while True:
            jpg = pipeline.latest_original_jpeg if kind == "original" else pipeline.latest_annotated_jpeg
            if jpg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.04)

    @app.get("/stream/original")
    def stream_original():
        return StreamingResponse(_mjpeg_gen("original"), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/stream/annotated")
    def stream_annotated():
        return StreamingResponse(_mjpeg_gen("annotated"), media_type="multipart/x-mixed-replace; boundary=frame")

    return app
