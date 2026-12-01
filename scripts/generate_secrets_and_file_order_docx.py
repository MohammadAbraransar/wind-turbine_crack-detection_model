"""Generate an untracked local Word (.docx) Master File Order, Config & Secrets Worksheet."""

from __future__ import annotations

import secrets
from datetime import datetime, timezone
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import RGBColor


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            table.rows[r_idx].cells[c_idx].text = str(val)


def build_secrets_and_order_doc(project_root: Path, out_docx: Path) -> Path:
    doc = Document()

    t = doc.add_heading("PRIVATE — Master Secrets, Environment & File Order Guide", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER

    warn = doc.add_paragraph()
    wr = warn.add_run(
        "SECURITY NOTICE: This file is gitignored (*SECRETS*.docx) and MUST NEVER be committed to GitHub "
        "or shared publicly. Keep your API keys, passwords, and network IPs strictly inside this local "
        "worksheet and your local `.env` files.\n"
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )
    wr.bold = True
    wr.font.color.rgb = RGBColor(0x99, 0x1B, 0x1B)

    # Generate fresh cryptographically random local service tokens for user convenience
    gen_jwt = secrets.token_urlsafe(48)
    gen_rover_tok = secrets.token_urlsafe(24)
    gen_infer_key = secrets.token_urlsafe(24)

    # ------------------------------------------------------------------
    # PART 1: COMPLETE ORDERED SECRETS & ENVIRONMENT VARIABLES (.env)
    # ------------------------------------------------------------------
    doc.add_heading("1. Ordered Environment & Secrets Sheet (Copy into `.env`)", level=1)
    doc.add_paragraph(
        "Fill in the `[ENTER ...]` placeholders below for each machine, then copy the block into `.env` "
        "on your Windows Laptop, Raspberry Pi, and External GPU Machine. Fresh random tokens were generated "
        "locally for `JWT_SECRET_KEY`, `ROVER_CONTROL_TOKEN`, and `INFERENCE_API_KEY`."
    )

    _add_table(
        doc,
        ["Order", "Variable Name", "Value / Generated Secret / Placeholder", "Used On Machine(s)"],
        [
            ["1", "APP_ENV", "development  (or production)", "All"],
            ["2", "LOG_LEVEL", "INFO", "All"],
            ["3", "STORAGE_ROOT", r"D:\wind-turbine_crack-detection_model\ssd_storage  (or /mnt/ssd512/... on GPU)", "Laptop + GPU"],
            ["4", "DATABASE_URL", r"sqlite:///D:/wind-turbine_crack-detection_model/ssd_storage/db/inspection.db", "Laptop / Backend"],
            ["5", "JWT_SECRET_KEY", gen_jwt, "Laptop / Backend"],
            ["6", "DEFAULT_ADMIN_USERNAME", "[ENTER ADMIN USERNAME, e.g. admin]", "Laptop / Backend"],
            ["7", "DEFAULT_ADMIN_PASSWORD", "[ENTER STRONG ADMIN PASSWORD]", "Laptop / Backend"],
            ["8", "ROVER_ESP32_IP", "[ENTER ESP32 IP, e.g. 192.168.4.1]", "Raspberry Pi"],
            ["9", "ROVER_BASE_URL", "http://[ENTER RASPBERRY_PI_IP]:8000", "Laptop + GPU"],
            ["10", "ROVER_CAM_STREAM_URL", "http://[ENTER RASPBERRY_PI_IP]:8000/cam_feed", "Laptop + GPU"],
            ["11", "ROVER_CONTROL_TOKEN", gen_rover_tok, "Raspberry Pi + Laptop"],
            ["12", "ROVER_LED_ENABLED", "false  (set true if LED wired to PCA9685)", "Raspberry Pi"],
            ["13", "ROVER_LED_PCA9685_CHANNEL", "[ENTER CHANNEL 2..15 IF WIRED, ELSE BLANK]", "Raspberry Pi"],
            ["14", "INFERENCE_SERVICE_URL", "http://[ENTER GPU_MACHINE_IP]:8090", "Laptop + GPU"],
            ["15", "INFERENCE_API_KEY", gen_infer_key, "Laptop + GPU"],
            ["16", "COMPUTE_DEVICE", "auto  (uses cuda:0 on GPU machine, cpu on laptop)", "GPU + Laptop"],
            ["17", "ACTIVE_MODEL_WEIGHTS", "[PATH TO TRAINED weights.pt ON GPU MACHINE]", "GPU"],
            ["18", "LLM_PROVIDER", "gemini  (or openai / none)", "Laptop / Backend"],
            ["19", "GEMINI_API_KEY", "[ENTER YOUR GEMINI API KEY]", "Laptop / Backend"],
            ["20", "GEMINI_MODEL", "gemini-2.5-flash", "Laptop / Backend"],
            ["21", "OPENAI_API_KEY", "[OPTIONAL IF USING OPENAI-COMPATIBLE LLM]", "Laptop / Backend"],
            ["22", "KAGGLE_USERNAME", "[ENTER KAGGLE USERNAME FOR CAI-SWTB]", "GPU / Dataset Node"],
            ["23", "KAGGLE_KEY", "[ENTER KAGGLE API KEY]", "GPU / Dataset Node"],
            ["24", "HF_TOKEN", "[OPTIONAL HUGGING FACE TOKEN]", "GPU / Dataset Node"],
        ],
    )

    # ------------------------------------------------------------------
    # PART 2: COMPLETE PROJECT FILE ORDER (EXECUTION & ARCHITECTURE ORDER)
    # ------------------------------------------------------------------
    doc.add_heading("2. Complete Project File Order (Sorted by System Layer)", level=1)

    ordered_files = [
        ("01. Root & Config", ".env.example", "Template of all environment variables (committed, placeholders only)."),
        ("01. Root & Config", ".gitignore", "Excludes .env, *SECRETS*.docx, .venv, ssd_storage, node_modules, dist."),
        ("01. Root & Config", "config/settings.py", "Pydantic-settings loader with fail-fast startup validation."),
        ("01. Root & Config", "storage/manager.py", "512 GB SSD directory manager, disconnect check, write probe, backups."),
        ("02. Rover Hardware", "rover_original/rover_app.py", "Untouched verbatim original Raspberry Pi Flask rover code."),
        ("02. Rover Hardware", "rover_pi/server.py", "Updated Pi server preserving /cam_feed, /gimbal/move, /rover/start|stop + /health & isolation."),
        ("03. Datasets (Phase 2-3)", "datasets/taxonomy.py", "Canonical 7-class taxonomy + conservative label alias mapping."),
        ("03. Datasets (Phase 2-3)", "datasets/catalog.py", "Verified real-world sources (ILIAD, DTU Nordtank Mendeley, YOLO-WTB, CAI-SWTB)."),
        ("03. Datasets (Phase 2-3)", "datasets/acquire.py", "Multi-source dataset downloader with SHA-256 verification & manifest.json/csv."),
        ("03. Datasets (Phase 2-3)", "datasets/validator.py", "Image integrity check, corruption detection, SHA-256 & pHash deduplication."),
        ("03. Datasets (Phase 2-3)", "datasets/annotations.py", "CVAT XML 1.1 <-> COCO JSON <-> YOLO .txt converters & quality checks."),
        ("03. Datasets (Phase 2-3)", "datasets/preprocess.py", "Blur/brightness quality metrics, letterbox, augmentations, leak-free grouped split."),
        ("04. Custom CV ML (Phase 4-6)", "ml/hardware.py", "Auto-detects CUDA GPU, VRAM, BF16/FP16 AMP, CPU, RAM, safe batch size."),
        ("04. Custom CV ML (Phase 4-6)", "ml/models.py", "From-scratch BladeMaskRCNN, BladeCrackUNet, BladeFasterRCNN (zero prior crack weights)."),
        ("04. Custom CV ML (Phase 4-6)", "ml/dataset_loader.py", "PyTorch Dataset loader for YOLO/COCO bounding boxes & masks."),
        ("04. Custom CV ML (Phase 4-6)", "ml/train.py", "Resumable training loop with AMP, early stopping, checkpoints, and JSONL logs."),
        ("04. Custom CV ML (Phase 4-6)", "ml/evaluate.py", "Independent test metrics: mAP50, mAP50-95, F1, IoU, Dice, FPS, confusion matrix."),
        ("04. Custom CV ML (Phase 4-6)", "ml/export.py", "Exports PyTorch weights to validated ONNX, TorchScript, and TensorRT (if trtexec present)."),
        ("05. Live Inference (Phase 7)", "inference_service/tracker.py", "Multi-frame IoU defect tracker assigning persistent TRK-XXXX IDs."),
        ("05. Live Inference (Phase 7)", "inference_service/severity.py", "Preliminary Low/Medium/High/Critical triage + mandatory expert-review disclaimer."),
        ("05. Live Inference (Phase 7)", "inference_service/engine.py", "Bounded latest-frame MJPEG consumer + overlay renderer + reconnection backoff."),
        ("05. Live Inference (Phase 7)", "inference_service/app.py", "FastAPI GPU inference microservice (/stream/original, /stream/annotated, /telemetry)."),
        ("06. NLP & RAG (Phase 9)", "nlp_rag/knowledge_base_docs/*.md", "Verified blade defect taxonomy & inspection SOP documents."),
        ("06. NLP & RAG (Phase 9)", "nlp_rag/retriever.py", "Hybrid BM25Okapi + TF-IDF cosine retriever with stopword filtering & score gate."),
        ("06. NLP & RAG (Phase 9)", "nlp_rag/assistant.py", "SQL-backed grounded inspection assistant with Gemini/OpenAI/deterministic synthesis."),
        ("06. NLP & RAG (Phase 9)", "nlp_rag/evaluate_rag.py", "Automated RAG evaluation (precision, recall, groundedness, hallucination guard)."),
        ("07. Backend & DB (Phase 10-13)", "backend/db/models.py", "SQLAlchemy ORM schema (sessions, defects, models, datasets, NLP chat, audit logs)."),
        ("07. Backend & DB (Phase 10-13)", "backend/db/session.py", "SQLite (WAL + FK) & PostgreSQL engine/session factory + Alembic config."),
        ("07. Backend & DB (Phase 10-13)", "backend/security.py", "JWT auth, bcrypt password hashing, RBAC role guards, audit logging."),
        ("07. Backend & DB (Phase 10-13)", "backend/schemas.py", "Pydantic request/response validation schemas."),
        ("07. Backend & DB (Phase 10-13)", "backend/main.py", "FastAPI REST v1 endpoints, monitoring, analytics, NLP, Rover proxy, UI serving."),
        ("07. Backend & DB (Phase 10-13)", "reporting/pdf_generator.py", "ReportLab PDF inspection report builder from actual DB rows & images."),
        ("08. Dashboard (Phase 11)", "dashboard/src/App.jsx", "React dark-industrial UI (Overview, Live, History, Analytics, Models, NLP, Monitoring)."),
        ("09. Scripts & Tests", "scripts/verify_hardware.py", "Probes OS, RAM, CPU, CUDA GPU, storage mount, and Rover reachability."),
        ("09. Scripts & Tests", "scripts/setup_*.{ps1,sh}", "Machine-specific setup scripts (Windows Laptop, Raspberry Pi, External GPU)."),
        ("09. Scripts & Tests", "tests/test_*.py", "11 automated pytest suites covering all subsystems."),
        ("10. Documentation", "docs/*.md & *.docx", "Phase 0 Audit, Architecture, Deployment, Security, Status & This Secrets Guide."),
    ]
    _add_table(doc, ["Layer", "File Path", "Purpose"], ordered_files)

    # ------------------------------------------------------------------
    # PART 3: READY-TO-COPY .env TEMPLATE BLOCK
    # ------------------------------------------------------------------
    doc.add_heading("3. Ready-to-Copy `.env` Starter Block (Windows Laptop)", level=1)
    env_block = (
        "APP_ENV=development\n"
        "LOG_LEVEL=INFO\n"
        r"STORAGE_ROOT=D:\wind-turbine_crack-detection_model\ssd_storage" + "\n"
        "DATABASE_URL=sqlite:///D:/wind-turbine_crack-detection_model/ssd_storage/db/inspection.db\n"
        f"JWT_SECRET_KEY={gen_jwt}\n"
        "DEFAULT_ADMIN_USERNAME=admin\n"
        "DEFAULT_ADMIN_PASSWORD=[CHANGE_THIS_PASSWORD]\n"
        "ROVER_ESP32_IP=192.168.4.1\n"
        "ROVER_BASE_URL=http://[RASPBERRY_PI_IP]:8000\n"
        "ROVER_CAM_STREAM_URL=http://[RASPBERRY_PI_IP]:8000/cam_feed\n"
        f"ROVER_CONTROL_TOKEN={gen_rover_tok}\n"
        "INFERENCE_SERVICE_URL=http://[GPU_MACHINE_IP]:8090\n"
        f"INFERENCE_API_KEY={gen_infer_key}\n"
        "COMPUTE_DEVICE=auto\n"
        "LLM_PROVIDER=gemini\n"
        "GEMINI_API_KEY=[PASTE_YOUR_GEMINI_API_KEY]\n"
        "GEMINI_MODEL=gemini-2.5-flash\n"
        "KAGGLE_USERNAME=[OPTIONAL_KAGGLE_USER]\n"
        "KAGGLE_KEY=[OPTIONAL_KAGGLE_KEY]\n"
    )
    p_code = doc.add_paragraph()
    rc = p_code.add_run(env_block)
    rc.font.name = "Consolas"

    doc.save(str(out_docx))
    return out_docx


if __name__ == "__main__":
    root = Path(r"D:\wind-turbine_crack-detection_model")
    out = root / "PRIVATE_SECRETS_AND_FILE_ORDER.docx"
    build_secrets_and_order_doc(root, out)
    print(f"Generated: {out} ({out.stat().st_size} bytes)")
