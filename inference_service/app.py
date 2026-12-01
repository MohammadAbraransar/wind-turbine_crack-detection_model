"""Standalone FastAPI Real-Time GPU Inference Microservice (Phase 7)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from config.settings import get_settings
from inference_service.engine import LiveStreamInferencePipeline, ModelPredictor
from ml.hardware import detect_compute_profile


def create_inference_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Wind Turbine Blade GPU Inference Service", version="1.0.0")

    predictor: Optional[ModelPredictor] = None
    weights_str = settings.ACTIVE_MODEL_WEIGHTS.strip()
    if weights_str:
        wp = Path(weights_str)
        if not wp.is_absolute():
            wp = settings.STORAGE_ROOT / "models" / wp
        if wp.is_file():
            predictor = ModelPredictor(
                weights_path=wp,
                conf_threshold=settings.INFERENCE_CONFIDENCE_THRESHOLD,
                requested_device=settings.COMPUTE_DEVICE,
            )

    pipeline = LiveStreamInferencePipeline(
        stream_url=settings.ROVER_CAM_STREAM_URL,
        predictor=predictor,
        queue_maxsize=settings.INFERENCE_QUEUE_MAXSIZE,
        tracker_iou=settings.TRACKER_IOU_THRESHOLD,
        tracker_max_missed=settings.TRACKER_MAX_MISSED_FRAMES,
    )
    app.state.pipeline = pipeline
    app.state.predictor = predictor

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

    @app.post("/stream/start")
    def start_stream():
        if not settings.ROVER_CAM_STREAM_URL or "<" in settings.ROVER_CAM_STREAM_URL:
            raise HTTPException(status_code=400, detail="ROVER_CAM_STREAM_URL is not configured.")
        pipeline.start()
        return {"status": "started", "stream_url": settings.ROVER_CAM_STREAM_URL}

    @app.post("/stream/stop")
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
