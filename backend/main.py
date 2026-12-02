"""Main FastAPI Backend Application (Phase 10, 12, 13)."""

from __future__ import annotations

import base64
import json
import logging
import os
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
import requests
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from backend.db.models import (
    AuditLog,
    DatasetVersionRecord,
    DefectRecord,
    InspectionSession,
    ModelVersionRecord,
    NLPConversationRecord,
    SystemEvent,
    UserAccount,
)
from backend.db.session import create_db_engine, get_db_dependency, init_db, make_session_factory
from backend.schemas import (
    CreateSessionRequest,
    DefectCreateRequest,
    GimbalMoveRequest,
    LoginRequest,
    ModelRegisterRequest,
    NLPQueryRequest,
    RoverDriveRequest,
    TokenResponse,
    UpdateSessionRequest,
)
from backend.security import (
    create_access_token,
    ensure_default_admin,
    record_audit_log,
    require_role,
    verify_password,
)
from config.settings import AppSettings, get_settings
from inference_service.engine import LiveStreamInferencePipeline, ModelPredictor
from inference_service.severity import PRELIMINARY_DISCLAIMER
from ml.hardware import detect_compute_profile
from nlp_rag.assistant import InspectionRAGAssistant
from nlp_rag.retriever import HybridKnowledgeRetriever
from reporting.pdf_generator import generate_inspection_pdf
from storage.manager import StorageManager

logger = logging.getLogger("backend_api")


def _probe_http_json(url: str, timeout: float = 1.5) -> Dict[str, Any]:
    if not url or "<" in url:
        return {"status": "UNAVAILABLE", "reason": "Endpoint not configured"}
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code < 400:
            return {"status": "ONLINE", "data": r.json()}
        return {"status": "DEGRADED", "status_code": r.status_code}
    except Exception as exc:
        return {"status": "UNAVAILABLE", "reason": str(exc)}


def create_app(settings_override: Optional[AppSettings] = None) -> FastAPI:
    settings = settings_override or get_settings()

    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    storage = StorageManager(
        root=settings.STORAGE_ROOT,
        warn_free_gb=settings.STORAGE_WARN_FREE_GB,
        min_free_gb=settings.STORAGE_MIN_FREE_GB,
    )
    storage.ensure_layout()

    engine = create_db_engine(settings.DATABASE_URL)
    init_db(engine)
    SessionLocal = make_session_factory(engine)
    get_db = get_db_dependency(SessionLocal)

    # Seed admin user if configured via env
    with SessionLocal() as db:
        ensure_default_admin(db, settings)

    # Build RAG retriever from verified KB docs
    kb_dirs = [
        Path(__file__).resolve().parent.parent / "nlp_rag" / "knowledge_base_docs",
        storage.path_for("knowledge_base"),
    ]
    retriever = HybridKnowledgeRetriever.from_directories(kb_dirs)
    rag_assistant = InspectionRAGAssistant(
        retriever=retriever,
        llm_provider=settings.LLM_PROVIDER,
        gemini_api_key=settings.GEMINI_API_KEY,
        gemini_model=settings.GEMINI_MODEL,
        openai_api_key=settings.OPENAI_API_KEY,
        openai_base_url=settings.OPENAI_BASE_URL,
        openai_model=settings.OPENAI_MODEL,
        top_k=settings.RAG_TOP_K,
        min_relevance=settings.RAG_MIN_RELEVANCE_SCORE,
        max_history_turns=settings.RAG_MAX_HISTORY_TURNS,
    )

    app = FastAPI(
        title="Wind Turbine Blade AI Inspection System API",
        version="1.0.0",
        description="Industrial backend APIs for live blade inspection, tracking, analytics, RAG, and reporting.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Simple in-memory per-IP rate limiter for sensitive endpoints
    rate_buckets: Dict[str, List[float]] = defaultdict(list)

    def _rate_limit(req: Request, max_per_min: int = 120) -> None:
        ip = req.client.host if req.client else "unknown"
        now = time.monotonic()
        bucket = [t for t in rate_buckets[ip] if now - t < 60.0]
        if len(bucket) >= max_per_min:
            raise HTTPException(status_code=429, detail="Rate limit exceeded.")
        bucket.append(now)
        rate_buckets[ip] = bucket

    require_viewer = require_role(settings, ("admin", "inspector", "viewer"))
    require_inspector = require_role(settings, ("admin", "inspector"))
    require_admin = require_role(settings, ("admin",))

    # -----------------------------------------------------------------------
    # HEALTH & SYSTEM MONITORING
    # -----------------------------------------------------------------------
    @app.get("/api/v1/health")
    def health(db: Session = Depends(get_db)):
        db_ok = True
        try:
            db.execute("SELECT 1" if not settings.DATABASE_URL.startswith("sqlite") else __import__("sqlalchemy").text("SELECT 1"))
        except Exception:
            db_ok = False
        ssd = storage.check_health()
        return {
            "status": "ok" if (db_ok and ssd.mounted) else "degraded",
            "database_connected": db_ok,
            "storage": ssd.to_dict(),
            "disclaimer": PRELIMINARY_DISCLAIMER,
        }

    @app.get("/api/v1/system/monitoring")
    def system_monitoring(db: Session = Depends(get_db)):
        ssd = storage.check_health()
        compute = detect_compute_profile(settings.COMPUTE_DEVICE)

        rover_probe = (
            _probe_http_json(f"{settings.ROVER_BASE_URL.rstrip('/')}/api/v1/rover/status")
            if settings.ROVER_BASE_URL
            else {"status": "UNAVAILABLE", "reason": "ROVER_BASE_URL not configured"}
        )
        infer_probe = (
            _probe_http_json(f"{settings.INFERENCE_SERVICE_URL.rstrip('/')}/health")
            if settings.INFERENCE_SERVICE_URL
            else {"status": "UNAVAILABLE", "reason": "INFERENCE_SERVICE_URL not configured"}
        )
        infer_telemetry = (
            _probe_http_json(f"{settings.INFERENCE_SERVICE_URL.rstrip('/')}/telemetry")
            if settings.INFERENCE_SERVICE_URL
            else {"status": "UNAVAILABLE"}
        )

        # Honest LLM availability check
        llm_status = "UNAVAILABLE"
        if settings.LLM_PROVIDER == "gemini" and settings.GEMINI_API_KEY:
            llm_status = "CONFIGURED"
        elif settings.LLM_PROVIDER == "openai" and settings.OPENAI_API_KEY:
            llm_status = "CONFIGURED"
        elif settings.LLM_PROVIDER == "none":
            llm_status = "LOCAL_DETERMINISTIC_ONLY"

        rover_data = rover_probe.get("data") or {}
        return {
            "raspberry_pi": {
                "status": rover_probe["status"],
                "reason": rover_probe.get("reason"),
                "camera": rover_data.get("camera") or {"available": None, "status": "UNAVAILABLE"},
                "esp32": rover_data.get("esp32") or {"reachable": None, "status": "UNAVAILABLE"},
                "gimbal": rover_data.get("gimbal") or {"available": None, "status": "UNAVAILABLE"},
            },
            "inference_service": {
                "status": infer_probe["status"],
                "reason": infer_probe.get("reason"),
                "health": infer_probe.get("data"),
                "telemetry": infer_telemetry.get("data"),
            },
            "gpu_host": {
                "local_backend": compute.backend,
                "local_device": compute.device_name,
                "vram_total_gb": compute.vram_total_gb if compute.backend == "cuda" else None,
                "gpu_utilization_pct": None,  # Populated only when external GPU reports real NVML/torch stats
                "remote_profile": (infer_probe.get("data") or {}).get("compute_profile"),
            },
            "host_machine": {
                "cpu_usage_pct": psutil.cpu_percent(interval=None),
                "ram_usage_pct": psutil.virtual_memory().percent,
                "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            },
            "storage": ssd.to_dict(),
            "nlp_service": {
                "status": llm_status,
                "provider": settings.LLM_PROVIDER,
                "kb_chunks_indexed": len(retriever.chunks),
            },
            "database": {"connected": True, "driver": settings.DATABASE_URL.split(":", 1)[0]},
        }

    # -----------------------------------------------------------------------
    # AUTHENTICATION
    # -----------------------------------------------------------------------
    @app.post("/api/v1/auth/login", response_model=TokenResponse)
    def login(body: LoginRequest, req: Request, db: Session = Depends(get_db)):
        _rate_limit(req, max_per_min=30)
        user = db.query(UserAccount).filter(UserAccount.username == body.username, UserAccount.is_active == True).first()
        if user is None or not verify_password(body.password, user.password_hash):
            record_audit_log(db, actor=body.username, action="login", resource="auth", outcome="denied")
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials.")
        token = create_access_token(
            username=user.username,
            role=user.role,
            secret_key=settings.JWT_SECRET_KEY,
            algorithm=settings.JWT_ALGORITHM,
            expires_minutes=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES,
        )
        record_audit_log(db, actor=user.username, action="login", resource="auth", outcome="success")
        return TokenResponse(access_token=token, role=user.role, username=user.username)

    # -----------------------------------------------------------------------
    # OVERVIEW & ANALYTICS (Strictly real database data)
    # -----------------------------------------------------------------------
    @app.get("/api/v1/overview")
    def overview(db: Session = Depends(get_db)):
        sessions = db.query(InspectionSession).order_by(InspectionSession.started_at.desc()).all()
        defects = db.query(DefectRecord).all()
        cat_counts = Counter(d.category for d in defects)
        sev_counts = Counter(d.preliminary_severity for d in defects)
        active_model = db.query(ModelVersionRecord).filter(ModelVersionRecord.is_active == True).first()

        latest = sessions[0] if sessions else None
        rover_probe = _probe_http_json(f"{settings.ROVER_BASE_URL.rstrip('/')}/health", timeout=1.0)
        infer_probe = _probe_http_json(f"{settings.INFERENCE_SERVICE_URL.rstrip('/')}/health", timeout=1.0)

        return {
            "total_inspections": len(sessions),
            "total_detected_defects": len(defects),
            "crack_count": cat_counts.get("crack", 0),
            "delamination_count": cat_counts.get("delamination", 0),
            "erosion_count": cat_counts.get("leading_edge_erosion", 0),
            "trailing_edge_count": cat_counts.get("trailing_edge_damage", 0),
            "scratches_count": cat_counts.get("surface_scratches", 0),
            "other_damage_count": cat_counts.get("other_visible_damage", 0),
            "healthy_surface_count": cat_counts.get("healthy_surface", 0),
            "severity_distribution": {
                "Low": sev_counts.get("Low", 0),
                "Medium": sev_counts.get("Medium", 0),
                "High": sev_counts.get("High", 0),
                "Critical": sev_counts.get("Critical", 0),
            },
            "latest_inspection": {
                "session_code": latest.session_code,
                "turbine_id": latest.turbine_id,
                "blade_id": latest.blade_id,
                "status": latest.status,
                "review_status": latest.review_status,
                "started_at": latest.started_at.isoformat(),
            } if latest else None,
            "camera_status": "ONLINE" if (rover_probe.get("data") or {}).get("camera_available") else rover_probe["status"],
            "rover_network_status": rover_probe["status"],
            "model_status": "LOADED" if (infer_probe.get("data") or {}).get("model_loaded") else ("REGISTERED" if active_model else "NOT_DEPLOYED"),
            "gpu_status": ((infer_probe.get("data") or {}).get("compute_profile") or {}).get("backend", "UNAVAILABLE"),
            "active_model_version": active_model.version if active_model else None,
            "stream_urls": {
                "rover_original": settings.ROVER_CAM_STREAM_URL if settings.ROVER_CAM_STREAM_URL and "<" not in settings.ROVER_CAM_STREAM_URL else None,
                "inference_original": f"{settings.INFERENCE_SERVICE_URL.rstrip('/')}/stream/original" if settings.INFERENCE_SERVICE_URL and "<" not in settings.INFERENCE_SERVICE_URL else None,
                "inference_annotated": f"{settings.INFERENCE_SERVICE_URL.rstrip('/')}/stream/annotated" if settings.INFERENCE_SERVICE_URL and "<" not in settings.INFERENCE_SERVICE_URL else None,
            },
        }

    @app.get("/api/v1/analytics")
    def analytics(db: Session = Depends(get_db)):
        sessions = db.query(InspectionSession).order_by(InspectionSession.started_at.asc()).all()
        defects = db.query(DefectRecord).all()
        models = db.query(ModelVersionRecord).order_by(ModelVersionRecord.created_at.asc()).all()

        trend = []
        for s in sessions:
            s_defs = [d for d in defects if d.session_id == s.id]
            trend.append(
                {
                    "session_code": s.session_code,
                    "turbine_id": s.turbine_id,
                    "started_at": s.started_at.isoformat(),
                    "defect_count": len(s_defs),
                    "high_critical_count": sum(1 for d in s_defs if d.preliminary_severity in ("High", "Critical")),
                }
            )

        return {
            "class_distribution": dict(Counter(d.category for d in defects)),
            "severity_distribution": dict(Counter(d.preliminary_severity for d in defects)),
            "inspection_trends": trend,
            "model_performance_history": [
                {
                    "version": m.version,
                    "architecture": m.architecture,
                    "created_at": m.created_at.isoformat(),
                    "metrics": m.metrics_json,
                }
                for m in models
            ],
        }

    # -----------------------------------------------------------------------
    # INSPECTION SESSIONS, DEFECTS & COMPARISON
    # -----------------------------------------------------------------------
    @app.get("/api/v1/inspections")
    def list_inspections(
        turbine_id: Optional[str] = None,
        review_status: Optional[str] = None,
        category: Optional[str] = None,
        severity: Optional[str] = None,
        db: Session = Depends(get_db),
    ):
        q = db.query(InspectionSession).order_by(InspectionSession.started_at.desc())
        if turbine_id:
            q = q.filter(InspectionSession.turbine_id.ilike(f"%{turbine_id}%"))
        if review_status:
            q = q.filter(InspectionSession.review_status == review_status)
        sessions = q.all()

        out = []
        for s in sessions:
            defs = s.defects
            if category:
                defs = [d for d in defs if d.category == category]
            if severity:
                defs = [d for d in defs if d.preliminary_severity == severity]
            if (category or severity) and not defs:
                continue
            out.append(
                {
                    "id": s.id,
                    "session_code": s.session_code,
                    "turbine_id": s.turbine_id,
                    "blade_id": s.blade_id,
                    "model_version": s.model_version,
                    "dataset_version": s.dataset_version,
                    "status": s.status,
                    "review_status": s.review_status,
                    "inspector_notes": s.inspector_notes,
                    "defect_count": len(defs),
                    "started_at": s.started_at.isoformat(),
                    "ended_at": s.ended_at.isoformat() if s.ended_at else None,
                }
            )
        return {"inspections": out}

    @app.post("/api/v1/inspections", status_code=201)
    def create_inspection(
        body: CreateSessionRequest,
        db: Session = Depends(get_db),
        claims: Dict[str, Any] = Depends(require_inspector),
    ):
        active_model = db.query(ModelVersionRecord).filter(ModelVersionRecord.is_active == True).first()
        code = f"INSP-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
        sess = InspectionSession(
            session_code=code,
            turbine_id=body.turbine_id,
            blade_id=body.blade_id,
            model_version=active_model.version if active_model else "unassigned",
            dataset_version=active_model.dataset_version if active_model else "unassigned",
            inspector_notes=body.inspector_notes,
        )
        db.add(sess)
        db.commit()
        db.refresh(sess)
        record_audit_log(db, actor=claims["sub"], action="create_inspection", resource=code)
        return {"id": sess.id, "session_code": sess.session_code, "started_at": sess.started_at.isoformat()}

    @app.get("/api/v1/inspections/{session_code}")
    def get_inspection(session_code: str, db: Session = Depends(get_db)):
        sess = db.query(InspectionSession).filter(InspectionSession.session_code == session_code).first()
        if sess is None:
            raise HTTPException(status_code=404, detail="Inspection session not found.")
        return {
            "id": sess.id,
            "session_code": sess.session_code,
            "turbine_id": sess.turbine_id,
            "blade_id": sess.blade_id,
            "model_version": sess.model_version,
            "dataset_version": sess.dataset_version,
            "status": sess.status,
            "review_status": sess.review_status,
            "inspector_notes": sess.inspector_notes,
            "started_at": sess.started_at.isoformat(),
            "ended_at": sess.ended_at.isoformat() if sess.ended_at else None,
            "defects": [
                {
                    "id": d.id,
                    "tracking_id": d.tracking_id,
                    "category": d.category,
                    "confidence": d.confidence,
                    "preliminary_severity": d.preliminary_severity,
                    "requires_expert_review": d.requires_expert_review,
                    "bbox_xyxy": d.bbox_json,
                    "area_ratio": d.area_ratio,
                    "observation_count": d.observation_count,
                    "raw_image_path": d.raw_image_path,
                    "annotated_image_path": d.annotated_image_path,
                    "detected_at": d.detected_at.isoformat(),
                }
                for d in sess.defects
            ],
        }

    @app.patch("/api/v1/inspections/{session_code}")
    def update_inspection(
        session_code: str,
        body: UpdateSessionRequest,
        db: Session = Depends(get_db),
        claims: Dict[str, Any] = Depends(require_inspector),
    ):
        sess = db.query(InspectionSession).filter(InspectionSession.session_code == session_code).first()
        if sess is None:
            raise HTTPException(status_code=404, detail="Inspection session not found.")
        if body.status is not None:
            sess.status = body.status
            if body.status in ("completed", "failed") and sess.ended_at is None:
                sess.ended_at = datetime.now(timezone.utc)
        if body.review_status is not None:
            sess.review_status = body.review_status
        if body.inspector_notes is not None:
            sess.inspector_notes = body.inspector_notes
        db.commit()
        record_audit_log(db, actor=claims["sub"], action="update_inspection", resource=session_code)
        return {"session_code": sess.session_code, "status": sess.status, "review_status": sess.review_status}

    @app.post("/api/v1/inspections/{session_code}/defects", status_code=201)
    def add_defect(
        session_code: str,
        body: DefectCreateRequest,
        db: Session = Depends(get_db),
        claims: Dict[str, Any] = Depends(require_inspector),
    ):
        sess = db.query(InspectionSession).filter(InspectionSession.session_code == session_code).first()
        if sess is None:
            raise HTTPException(status_code=404, detail="Inspection session not found.")
        rec = DefectRecord(
            session_id=sess.id,
            tracking_id=body.tracking_id,
            category=body.category,
            confidence=body.confidence,
            preliminary_severity=body.preliminary_severity,
            requires_expert_review=body.requires_expert_review,
            bbox_json=body.bbox_xyxy,
            area_ratio=body.area_ratio,
            observation_count=body.observation_count,
            raw_image_path=body.raw_image_path,
            annotated_image_path=body.annotated_image_path,
            model_version=sess.model_version,
        )
        if body.preliminary_severity in ("High", "Critical"):
            sess.review_status = "expert_review_required"
        db.add(rec)
        db.commit()
        db.refresh(rec)
        return {"id": rec.id, "tracking_id": rec.tracking_id}

    @app.post("/api/v1/inspections/{session_code}/analyze-frame")
    async def analyze_inspection_frame(
        session_code: str,
        file: UploadFile = File(...),
        db: Session = Depends(get_db),
        claims: Dict[str, Any] = Depends(require_inspector),
    ):
        """Run live defect detection on a captured blade frame and persist results + evidence."""
        sess = db.query(InspectionSession).filter(InspectionSession.session_code == session_code).first()
        if sess is None:
            raise HTTPException(status_code=404, detail="Inspection session not found.")
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty frame payload.")
        storage.assert_ready_for_write()

        frame_id = f"{session_code}_{uuid.uuid4().hex[:8]}"
        raw_path = storage.path_for("inspections/images") / f"{frame_id}.jpg"
        ann_path = storage.path_for("inspections/annotated") / f"{frame_id}_ann.jpg"
        raw_path.write_bytes(raw_bytes)

        infer_res: Optional[Dict[str, Any]] = None
        if settings.INFERENCE_SERVICE_URL and "<" not in settings.INFERENCE_SERVICE_URL:
            try:
                headers = {"X-Inference-Key": settings.INFERENCE_API_KEY} if settings.INFERENCE_API_KEY else {}
                r = requests.post(
                    f"{settings.INFERENCE_SERVICE_URL.rstrip('/')}/predict",
                    files={"file": (file.filename or "frame.jpg", raw_bytes, "image/jpeg")},
                    headers=headers,
                    timeout=10.0,
                )
                if r.status_code < 400:
                    infer_res = r.json()
            except Exception:
                infer_res = None

        if infer_res is None:
            # Fallback to local ModelPredictor using active model in DB or settings
            active_m = db.query(ModelVersionRecord).filter(ModelVersionRecord.is_active == True).first()
            w_path = Path(active_m.weights_path) if active_m else (Path(settings.ACTIVE_MODEL_WEIGHTS) if settings.ACTIVE_MODEL_WEIGHTS else None)
            if not w_path or not w_path.is_file():
                raise HTTPException(
                    status_code=503,
                    detail="Neither external inference service nor local active model weights are available.",
                )
            local_pred = getattr(app.state, "_local_predictor", None)
            if local_pred is None or str(local_pred.weights_path) != str(w_path):
                local_pred = ModelPredictor(
                    weights_path=w_path,
                    conf_threshold=settings.INFERENCE_CONFIDENCE_THRESHOLD,
                    requested_device=settings.COMPUTE_DEVICE,
                )
                app.state._local_predictor = local_pred
                app.state._local_pipeline = LiveStreamInferencePipeline(stream_url="", predictor=local_pred)
            res_local = app.state._local_pipeline.process_single_jpeg(raw_bytes, fps=0.0)
            infer_res = {
                "model_version": local_pred.model_version,
                "detections": res_local["detections"],
                "inference_latency_ms": res_local["inference_latency_ms"],
                "annotated_jpeg_b64": base64.b64encode(res_local["annotated_jpeg"]).decode("ascii"),
            }

        ann_bytes = base64.b64decode(infer_res["annotated_jpeg_b64"]) if infer_res.get("annotated_jpeg_b64") else raw_bytes
        ann_path.write_bytes(ann_bytes)

        saved_defects = []
        for det in infer_res.get("detections", []):
            sev_val = det.get("preliminary_severity", "Low")
            rec = DefectRecord(
                session_id=sess.id,
                tracking_id=det.get("tracking_id", f"TRK-{uuid.uuid4().hex[:4].upper()}"),
                category=det["class_name"],
                confidence=float(det["confidence"]),
                preliminary_severity=sev_val,
                requires_expert_review=bool(det.get("requires_expert_review", True)),
                bbox_json=det.get("bbox_xyxy", []),
                area_ratio=float(det.get("area_ratio", 0.0)),
                observation_count=int(det.get("observation_count", 1)),
                raw_image_path=str(raw_path),
                annotated_image_path=str(ann_path),
                model_version=str(infer_res.get("model_version") or sess.model_version),
            )
            if sev_val in ("High", "Critical"):
                sess.review_status = "expert_review_required"
            db.add(rec)
            saved_defects.append(det)
        db.commit()
        record_audit_log(db, actor=claims["sub"], action="analyze_frame", resource=session_code, details={"detections": len(saved_defects)})
        return {
            "session_code": session_code,
            "model_version": infer_res.get("model_version"),
            "inference_latency_ms": infer_res.get("inference_latency_ms"),
            "detections_saved": len(saved_defects),
            "detections": saved_defects,
            "raw_image_path": str(raw_path),
            "annotated_image_path": str(ann_path),
        }

    @app.get("/api/v1/inspections/compare/{code_a}/{code_b}")
    def compare_inspections(code_a: str, code_b: str, db: Session = Depends(get_db)):
        sa = db.query(InspectionSession).filter(InspectionSession.session_code == code_a).first()
        sb = db.query(InspectionSession).filter(InspectionSession.session_code == code_b).first()
        if not sa or not sb:
            raise HTTPException(status_code=404, detail="One or both inspection sessions not found.")
        return {
            "session_a": {
                "session_code": sa.session_code,
                "defect_count": len(sa.defects),
                "categories": dict(Counter(d.category for d in sa.defects)),
                "severities": dict(Counter(d.preliminary_severity for d in sa.defects)),
            },
            "session_b": {
                "session_code": sb.session_code,
                "defect_count": len(sb.defects),
                "categories": dict(Counter(d.category for d in sb.defects)),
                "severities": dict(Counter(d.preliminary_severity for d in sb.defects)),
            },
            "delta_defects_a_minus_b": len(sa.defects) - len(sb.defects),
        }

    # -----------------------------------------------------------------------
    # PDF INSPECTION REPORT GENERATION & DOWNLOAD
    # -----------------------------------------------------------------------
    @app.post("/api/v1/reports/{session_code}/generate")
    def generate_report(session_code: str, db: Session = Depends(get_db)):
        sess = db.query(InspectionSession).filter(InspectionSession.session_code == session_code).first()
        if sess is None:
            raise HTTPException(status_code=404, detail="Inspection session not found.")
        storage.assert_ready_for_write()
        out_pdf = storage.path_for("reports") / f"report_{session_code}.pdf"
        defects_list = [
            {
                "tracking_id": d.tracking_id,
                "category": d.category,
                "confidence": d.confidence,
                "preliminary_severity": d.preliminary_severity,
                "requires_expert_review": d.requires_expert_review,
                "observation_count": d.observation_count,
                "raw_image_path": d.raw_image_path,
                "annotated_image_path": d.annotated_image_path,
            }
            for d in sess.defects
        ]
        prev = (
            db.query(InspectionSession)
            .filter(InspectionSession.turbine_id == sess.turbine_id, InspectionSession.id < sess.id)
            .order_by(InspectionSession.id.desc())
            .first()
        )
        prev_summary = (
            {"session_code": prev.session_code, "defect_count": len(prev.defects)} if prev else None
        )
        generate_inspection_pdf(
            session_data={
                "session_code": sess.session_code,
                "turbine_id": sess.turbine_id,
                "blade_id": sess.blade_id,
                "started_at": sess.started_at.isoformat(),
                "ended_at": sess.ended_at.isoformat() if sess.ended_at else None,
                "model_version": sess.model_version,
                "dataset_version": sess.dataset_version,
                "review_status": sess.review_status,
                "inspector_notes": sess.inspector_notes,
            },
            defects=defects_list,
            output_pdf_path=out_pdf,
            previous_session_summary=prev_summary,
        )
        return {"session_code": session_code, "report_path": str(out_pdf), "download_url": f"/api/v1/reports/{session_code}/download"}

    @app.get("/api/v1/reports/{session_code}/download")
    def download_report(session_code: str):
        pdf_path = storage.path_for("reports") / f"report_{session_code}.pdf"
        if not pdf_path.is_file():
            raise HTTPException(status_code=404, detail="Report has not been generated yet.")
        return FileResponse(str(pdf_path), media_type="application/pdf", filename=f"inspection_{session_code}.pdf")

    # -----------------------------------------------------------------------
    # AI MODEL & DATASET METADATA MANAGEMENT (Admin RBAC for mutations)
    # -----------------------------------------------------------------------
    @app.get("/api/v1/models")
    def list_models(db: Session = Depends(get_db)):
        rows = db.query(ModelVersionRecord).order_by(ModelVersionRecord.created_at.desc()).all()
        return {
            "models": [
                {
                    "version": m.version,
                    "architecture": m.architecture,
                    "dataset_version": m.dataset_version,
                    "weights_path": m.weights_path,
                    "is_active": m.is_active,
                    "deployment_status": m.deployment_status,
                    "metrics": m.metrics_json,
                    "created_at": m.created_at.isoformat(),
                }
                for m in rows
            ]
        }

    @app.post("/api/v1/models/register", status_code=201)
    def register_model(
        body: ModelRegisterRequest,
        db: Session = Depends(get_db),
        claims: Dict[str, Any] = Depends(require_admin),
    ):
        if body.is_active:
            db.query(ModelVersionRecord).update({"is_active": False})
        existing = db.query(ModelVersionRecord).filter(ModelVersionRecord.version == body.version).first()
        if existing:
            existing.architecture = body.architecture
            existing.dataset_version = body.dataset_version
            existing.weights_path = body.weights_path
            existing.is_active = body.is_active
            existing.metrics_json = body.metrics_json
            existing.deployment_status = "active" if body.is_active else "registered"
        else:
            db.add(
                ModelVersionRecord(
                    version=body.version,
                    architecture=body.architecture,
                    dataset_version=body.dataset_version,
                    weights_path=body.weights_path,
                    is_active=body.is_active,
                    deployment_status="active" if body.is_active else "registered",
                    metrics_json=body.metrics_json,
                )
            )
        db.commit()
        record_audit_log(db, actor=claims["sub"], action="register_model", resource=body.version)
        return {"status": "registered", "version": body.version}

    @app.get("/api/v1/datasets")
    def list_datasets(db: Session = Depends(get_db)):
        manifest_file = storage.path_for("datasets") / "manifest.json"
        manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.is_file() else None
        db_versions = db.query(DatasetVersionRecord).order_by(DatasetVersionRecord.created_at.desc()).all()
        return {
            "manifest": manifest,
            "registered_versions": [
                {
                    "version": d.version,
                    "total_images": d.total_images,
                    "total_size_mb": d.total_size_mb,
                    "created_at": d.created_at.isoformat(),
                }
                for d in db_versions
            ],
        }

    # -----------------------------------------------------------------------
    # NLP & RAG ASSISTANT API
    # -----------------------------------------------------------------------
    @app.post("/api/v1/nlp/ask")
    def ask_nlp(body: NLPQueryRequest, req: Request, db: Session = Depends(get_db)):
        _rate_limit(req, max_per_min=40)
        past = (
            db.query(NLPConversationRecord)
            .filter(NLPConversationRecord.conversation_key == body.conversation_key)
            .order_by(NLPConversationRecord.created_at.asc())
            .all()
        )
        history = [{"role": m.role, "content": m.content} for m in past]
        result = rag_assistant.answer(body.question, db=db, history=history)

        db.add(NLPConversationRecord(conversation_key=body.conversation_key, role="user", content=body.question))
        db.add(
            NLPConversationRecord(
                conversation_key=body.conversation_key,
                role="assistant",
                content=result["answer"],
                citations_json=result["citations"],
            )
        )
        db.commit()
        return result

    @app.get("/api/v1/nlp/history/{conversation_key}")
    def get_nlp_history(conversation_key: str, db: Session = Depends(get_db)):
        rows = (
            db.query(NLPConversationRecord)
            .filter(NLPConversationRecord.conversation_key == conversation_key)
            .order_by(NLPConversationRecord.created_at.asc())
            .all()
        )
        return {
            "conversation_key": conversation_key,
            "messages": [
                {
                    "role": r.role,
                    "content": r.content,
                    "citations": r.citations_json,
                    "created_at": r.created_at.isoformat(),
                }
                for r in rows
            ],
        }

    # -----------------------------------------------------------------------
    # PROTECTED ROVER PROXY ENDPOINTS (Authenticated + Audited)
    # -----------------------------------------------------------------------
    def _rover_headers() -> Dict[str, str]:
        return {"X-Rover-Token": settings.ROVER_CONTROL_TOKEN} if settings.ROVER_CONTROL_TOKEN else {}

    @app.post("/api/v1/rover/drive/start")
    def proxy_rover_start(
        body: RoverDriveRequest,
        db: Session = Depends(get_db),
        claims: Dict[str, Any] = Depends(require_inspector),
    ):
        if not settings.ROVER_BASE_URL or "<" in settings.ROVER_BASE_URL:
            raise HTTPException(status_code=503, detail="ROVER_BASE_URL is not configured.")
        try:
            r = requests.post(
                f"{settings.ROVER_BASE_URL.rstrip('/')}/api/v1/rover/start",
                json={"dir": body.dir},
                headers=_rover_headers(),
                timeout=1.0,
            )
            record_audit_log(db, actor=claims["sub"], action="rover_start", resource=body.dir)
            return JSONResponse(status_code=r.status_code, content=r.json())
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Rover unreachable: {exc}") from exc

    @app.post("/api/v1/rover/drive/stop")
    def proxy_rover_stop(
        db: Session = Depends(get_db),
        claims: Dict[str, Any] = Depends(require_inspector),
    ):
        if not settings.ROVER_BASE_URL or "<" in settings.ROVER_BASE_URL:
            raise HTTPException(status_code=503, detail="ROVER_BASE_URL is not configured.")
        try:
            r = requests.post(
                f"{settings.ROVER_BASE_URL.rstrip('/')}/api/v1/rover/stop",
                headers=_rover_headers(),
                timeout=1.0,
            )
            record_audit_log(db, actor=claims["sub"], action="rover_stop", resource="rover")
            return JSONResponse(status_code=r.status_code, content=r.json())
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Rover unreachable: {exc}") from exc

    @app.post("/api/v1/rover/gimbal/move")
    def proxy_gimbal_move(
        body: GimbalMoveRequest,
        db: Session = Depends(get_db),
        claims: Dict[str, Any] = Depends(require_inspector),
    ):
        if not settings.ROVER_BASE_URL or "<" in settings.ROVER_BASE_URL:
            raise HTTPException(status_code=503, detail="ROVER_BASE_URL is not configured.")
        try:
            r = requests.post(
                f"{settings.ROVER_BASE_URL.rstrip('/')}/api/v1/gimbal/move",
                json={"dir": body.dir},
                headers=_rover_headers(),
                timeout=1.0,
            )
            record_audit_log(db, actor=claims["sub"], action="gimbal_move", resource=body.dir)
            return JSONResponse(status_code=r.status_code, content=r.json())
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Rover unreachable: {exc}") from exc

    # Serve compiled React dashboard if built
    dist_dir = Path(__file__).resolve().parent.parent / "dashboard" / "dist"
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="dashboard")

    return app


def run() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(create_app(settings), host=settings.BACKEND_HOST, port=settings.BACKEND_PORT)


if __name__ == "__main__":
    run()
