"""End-to-end tests for FastAPI backend, SQLite persistence, RBAC, PDF reports, and RAG."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import create_app
from config.settings import AppSettings
from nlp_rag.evaluate_rag import run_rag_evaluation


def test_full_backend_e2e_flow_and_rag(tmp_path):
    ssd = tmp_path / "ssd"
    db_path = ssd / "db" / "test_inspection.db"
    settings = AppSettings(
        APP_ENV="test",
        STORAGE_ROOT=ssd,
        STORAGE_WARN_FREE_GB=0.01,
        STORAGE_MIN_FREE_GB=0.001,
        DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
        JWT_SECRET_KEY="test-secret-key-at-least-32-chars-long",
        DEFAULT_ADMIN_USERNAME="inspector_admin",
        DEFAULT_ADMIN_PASSWORD="StrongTestPassword!99",
        LLM_PROVIDER="none",
        ROVER_BASE_URL="",
        INFERENCE_SERVICE_URL="",
    )

    app = create_app(settings_override=settings)
    client = TestClient(app)

    # 1. Health & honest unavailable system monitoring
    assert client.get("/api/v1/health").status_code == 200
    mon = client.get("/api/v1/system/monitoring").json()
    assert mon["raspberry_pi"]["status"] == "UNAVAILABLE"
    assert mon["inference_service"]["status"] == "UNAVAILABLE"

    # 2. Protected route rejects unauthenticated user
    unauth = client.post("/api/v1/inspections", json={"turbine_id": "WTG-01", "blade_id": "B1"})
    assert unauth.status_code == 401

    # 3. Login & create inspection + record defect with real image
    tok = client.post(
        "/api/v1/auth/login",
        json={"username": "inspector_admin", "password": "StrongTestPassword!99"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {tok}"}

    s1 = client.post(
        "/api/v1/inspections",
        json={"turbine_id": "WTG-01", "blade_id": "B1", "inspector_notes": "Root section pass"},
        headers=headers,
    ).json()
    code1 = s1["session_code"]

    raw_img = ssd / "inspections" / "images" / "frame1.jpg"
    Image.fromarray(np.full((120, 160, 3), 180, dtype=np.uint8)).save(raw_img)

    d_res = client.post(
        f"/api/v1/inspections/{code1}/defects",
        json={
            "tracking_id": "TRK-0001",
            "category": "crack",
            "confidence": 0.91,
            "preliminary_severity": "High",
            "requires_expert_review": True,
            "bbox_xyxy": [10, 20, 90, 80],
            "area_ratio": 0.04,
            "observation_count": 7,
            "raw_image_path": str(raw_img),
            "annotated_image_path": str(raw_img),
        },
        headers=headers,
    )
    assert d_res.status_code == 201

    # 4. Overview reflects real DB counts (zero fake data)
    ov = client.get("/api/v1/overview").json()
    assert ov["total_inspections"] == 1
    assert ov["total_detected_defects"] == 1
    assert ov["crack_count"] == 1

    # 5. PDF report generation & download
    pdf_gen = client.post(f"/api/v1/reports/{code1}/generate")
    assert pdf_gen.status_code == 200
    pdf_dl = client.get(pdf_gen.json()["download_url"])
    assert pdf_dl.status_code == 200
    assert pdf_dl.content.startswith(b"%PDF-")

    # 6. Grounded NLP / RAG query against real DB + KB
    nlp_res = client.post(
        "/api/v1/nlp/ask",
        json={"question": "Show all high-severity suspected defects and explain cracking vs delamination."},
    ).json()
    assert "TRK-0001" in nlp_res["answer"]
    assert len(nlp_res["citations"]) >= 1

    # 7. Run automated RAG evaluation suite
    kb_dir = Path(__file__).resolve().parent.parent / "nlp_rag" / "knowledge_base_docs"
    rag_eval = run_rag_evaluation(kb_dir)
    assert rag_eval["answer_groundedness_rate"] == 1.0
    assert rag_eval["hallucination_rate_on_unanswerable"] == 0.0
