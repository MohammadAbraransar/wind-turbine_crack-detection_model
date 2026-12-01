"""Generate a professional Word (.docx) engineering status & remaining work report."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x0B, 0x3D, 0x6E)


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
    for r_idx, row in enumerate(rows, start=1):
        cells = table.rows[r_idx].cells
        for c_idx, val in enumerate(row):
            cells[c_idx].text = str(val)


def build_report(out_path: Path) -> Path:
    doc = Document()

    # Title
    title = doc.add_heading("Next-Generation AI Wind Turbine Blade Inspection System", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    sub = doc.add_paragraph(
        f"Engineering Implementation Report, Honesty Verification & Remaining Work Plan\n"
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | "
        f"Project Path: D:\\wind-turbine_crack-detection_model"
    )
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Section 1: Direct Honest Answer on 10 GB Dataset, Real-Time Stream, and Model Training
    _add_heading(doc, "1. Direct Verification: Did We Use 10 GB+ & Real-Time Dataset?", level=1)
    p1 = doc.add_paragraph()
    r = p1.add_run("HONEST STATUS: NOT YET AT 10 GB+, AND LIVE HARDWARE WAS NOT PHYSICALLY CONNECTED.\n")
    r.bold = True
    r.font.color.rgb = RGBColor(0x99, 0x1B, 0x1B)

    bullets_honest = [
        (
            "Dataset Downloaded Locally (~0.0474 GB / 48.5 MB): ",
            "We downloaded 483 real wind turbine blade inspection images (473 annotated images from ILIAD "
            "[586x371 to 640x960] + 10 sample 5280x2970 DTU Nordtank drone images from Mendeley DOI "
            "10.17632/hd96prn3nc.2 + 10 annotation files from imadgohar/DTU-annotations). "
            "There is a 9.9526 GB shortfall vs. the 10 GB target because Mendeley downloads were capped "
            "(--mendeley-max-files 10) on this 3.87 GB RAM laptop, and Kaggle CAI-SWTB requires KAGGLE_USERNAME / KAGGLE_KEY.",
        ),
        (
            "Full 701+ File Mendeley & Multi-GB Scaling Ready: ",
            "The Mendeley Public API verified 701 high-resolution drone files available remotely (0 SHA-256 failures). "
            "Running datasets/acquire.py without --mendeley-max-files on your 512 GB SSD / External GPU Machine will fetch "
            "the full dataset + YOLO-WTB (t6fwpc735s.1) + supplementary sources. Additional DTU drone video datasets "
            "(e.g., 2024-DTU Riso inspection videos) or field rover recordings may be needed to exceed 10 GB total.",
        ),
        (
            "Computer Vision Model Training Status (CPU Smoke Run Only): ",
            "This laptop has 3.87 GB RAM, Intel HD Graphics 4000, and no NVIDIA CUDA GPU. Therefore, we built the complete "
            "from-scratch training pipeline (Mask R-CNN, Attention-Residual U-Net, Faster R-CNN; strictly zero legacy "
            "crack weights) and verified it with a 2-epoch, 16-image CPU smoke run (train loss 1.25877 -> 1.02601, "
            "val loss 1.07239 -> 0.93414, ONNX & TorchScript exported, mAP50 = 0.0 as expected for 2 CPU epochs). "
            "Full 50+ epoch training for high accuracy MUST be executed on your External GPU Machine.",
        ),
        (
            "Real-Time Camera Feed Status: ",
            "The inference service (inference_service/engine.py) is engineered to connect directly to the Rover's "
            "actual MJPEG endpoint (http://<RASPBERRY_PI_IP>:8000/cam_feed) discovered in Phase 0—never prerecorded "
            "footage. However, physical Raspberry Pi + Arducam + ESP32 hardware was not connected during this session, "
            "so Rover routes were verified via Flask test client in software-isolated mode.",
        ),
    ]
    for lead, body in bullets_honest:
        bp = doc.add_paragraph(style="List Bullet")
        rl = bp.add_run(lead)
        rl.bold = True
        bp.add_run(body)

    # Section 2: Verified Hardware Environment
    _add_heading(doc, "2. Inspected Development Laptop Hardware (Actual Probe)", level=1)
    _add_table(
        doc,
        ["Metric", "Measured Value"],
        [
            ["OS / Machine", "Windows-10-10.0.19045-SP0 (AMD64)"],
            ["Python / Torch", "Python 3.13.3 | PyTorch 2.7.1+cpu"],
            ["RAM", "3.87 GB total (1.09 GB available during probe)"],
            ["GPU", "Intel(R) HD Graphics 4000 (No NVIDIA CUDA GPU)"],
            ["Storage (D:\\)", "238.23 GB total, ~116.04 GB free (SSD project root)"],
        ],
    )

    # Section 3: Everything Completed (Phases 0-15)
    _add_heading(doc, "3. Everything Built & Verified Across Phases 0–15", level=1)
    _add_table(
        doc,
        ["Phase", "Component / Module", "What Was Implemented & Verified"],
        [
            ["Phase 0", "rover_original/rover_app.py & docs/PHASE0_ROVER_AUDIT.md",
             "Preserved verbatim Rover Flask app; audited /cam_feed (640x480 MJPEG, Continuous AF), "
             "/gimbal/move (PCA9685 0x40 Ch0/1), /rover/start|stop (ESP32 192.168.4.1), and documented 10 issues."],
            ["Phase 1", "config/settings.py, .env.example, storage/manager.py, scripts/verify_hardware.py",
             "Zero-hardcoding pydantic-settings validation (fail-fast ConfigurationError), 512 GB SSD directory "
             "layout, disconnect detection, write probes, and non-destructive timestamped backups."],
            ["Phase 2–3", "datasets/{taxonomy,catalog,acquire,validator,annotations,preprocess}.py",
             "7-class canonical taxonomy, Mendeley/GitHub/Kaggle catalog, real download of 483 blade images + "
             "SHA-256/pHash dedup (0 corrupt, 0 exact dups), CVAT XML <-> COCO JSON <-> YOLO converters, "
             "and leakage-free grouped train/val/test splitting."],
            ["Phase 4–6", "ml/{hardware,models,dataset_loader,train,evaluate,export}.py",
             "GPU/CPU auto-tuning, 3 brand-new architectures from scratch (BladeMaskRCNN, BladeCrackUNet, "
             "BladeFasterRCNN — zero prior crack weights), resumable checkpoints, AMP, confusion matrix + mAP/IoU/Dice "
             "evaluator, and validated ONNX + TorchScript export."],
            ["Phase 7–8", "rover_pi/server.py & inference_service/{engine,tracker,severity,app}.py",
             "Extended Rover server (preserved routes + /health, /api/v1/rover/status, snapshot, optional LED, "
             "persistent ESP32 Session, safety isolation) + bounded-queue live inference, IoU TRK-XXXX tracker, "
             "preliminary severity rules with mandatory expert review disclaimer."],
            ["Phase 9", "nlp_rag/{retriever,assistant,evaluate_rag}.py & knowledge_base_docs/",
             "Hybrid BM25 + TF-IDF retriever, SQL-backed deterministic DB tools, Gemini/OpenAI configurable client "
             "+ grounded fallback. RAG Eval: 100% groundedness, 0% hallucination on unanswerable query, 1.41 ms mean latency."],
            ["Phase 10–12", "backend/, reporting/pdf_generator.py, dashboard/",
             "SQLAlchemy ORM (SQLite/PostgreSQL) + Alembic config, FastAPI REST v1 with JWT/RBAC & audit logs, "
             "ReportLab PDF generator with real captured/annotated frames, and compiled React + Vite dark industrial UI."],
            ["Phase 13–15", "tests/, scripts/, docs/, dist/wind-turbine_crack-detection_model.zip",
             "11/11 pytest tests passing (24.16s), deployment scripts for Pi/GPU/Windows, complete docs, "
             "and packaged 68-file deliverable ZIP (129,839 bytes)."],
        ],
    )

    # Section 4: Remaining Left-Over Work
    _add_heading(doc, "4. Remaining Left-Over Tasks (Require Your Hardware / Keys)", level=1)
    remaining = [
        ("1. Acquire Full 10 GB+ Dataset on 512 GB SSD (External GPU Machine): ",
         "Plug in your 512 GB SSD, set STORAGE_ROOT in .env, set KAGGLE_USERNAME & KAGGLE_KEY (optional for CAI-SWTB), "
         "and run `python -m datasets.acquire --storage-root $STORAGE_ROOT` without --mendeley-max-files to download all "
         "701 DTU Nordtank high-res images + YOLO-WTB Mendeley + additional DTU/Zenodo inspection videos if needed to hit 10+ GB."),
        ("2. Annotation Review & Polygon Refinement (CVAT): ",
         "Review auto-imported bounding boxes and add pixel-level polygon masks in CVAT for hairline cracks, delamination, "
         "and leading-edge erosion on newly acquired raw DTU images (which currently have only partial external box annotations)."),
        ("3. Full-Scale External GPU Training & Architecture Benchmarking: ",
         "Run `ml/train.py` for 50–100 epochs at 640x640+ on your CUDA GPU for both `blade_mask_rcnn` and `blade_crack_unet`, "
         "run `ml/evaluate.py` on the independent test split to benchmark real mAP50, IoU, Dice, F1, and FPS, and export TensorRT/ONNX."),
        ("4. Physical Raspberry Pi + ESP32 + Arducam Integration Test: ",
         "Deploy `rover_pi/server.py` to the Raspberry Pi 4B, configure `ROVER_ESP32_IP` and `ROVER_CONTROL_TOKEN` in `.env`, "
         "verify `/cam_feed`, `/gimbal/move`, `/rover/start`, `/rover/stop`, and LED channel (if wired) on the actual rover."),
        ("5. Live End-to-End GPU Inference Stream Test: ",
         "Set `ROVER_CAM_STREAM_URL=http://<PI_IP>:8000/cam_feed` and `ACTIVE_MODEL_WEIGHTS` on the External GPU Machine, "
         "launch `inference_service.app:create_inference_app`, and verify dual feeds + DB persistence + PDF reports on real live blades."),
        ("6. Configure Gemini API Key & Test Live LLM Synthesis: ",
         "Add `GEMINI_API_KEY` (and `DEFAULT_ADMIN_USERNAME` / `DEFAULT_ADMIN_PASSWORD`) in `.env` on the control laptop "
         "to enable full Gemini-powered natural language inspection summaries on top of the verified SQL+RAG pipeline."),
    ]
    for lead, body in remaining:
        bp = doc.add_paragraph(style="List Bullet")
        rl = bp.add_run(lead)
        rl.bold = True
        bp.add_run(body)

    # Section 5: Exact Commands by Machine
    _add_heading(doc, "5. Exact Next Commands (Separated by Machine)", level=1)
    _add_table(
        doc,
        ["Machine", "Commands to Run Next"],
        [
            ["Raspberry Pi SSH Terminal",
             "cd /path/to/wind-turbine_crack-detection_model\n"
             "./scripts/setup_raspberry_pi.sh\n"
             "# Edit .env: set ROVER_ESP32_IP=<ESP32_IP>\n"
             ".venv/bin/python rover_pi/server.py"],
            ["External GPU Machine Terminal",
             "cd /path/to/wind-turbine_crack-detection_model\n"
             "cp .env.example .env  # Set STORAGE_ROOT and ROVER_CAM_STREAM_URL\n"
             "./scripts/setup_gpu_machine.sh\n"
             "export PYTHONPATH=.\n"
             ".venv/bin/python -m datasets.acquire --storage-root \"$STORAGE_ROOT\"\n"
             ".venv/bin/python -m ml.train --dataset-root \"$STORAGE_ROOT/datasets/raw\" --storage-root \"$STORAGE_ROOT\" --architecture blade_mask_rcnn --epochs 50 --image-size 640 --version v1.0.0-maskrcnn\n"
             ".venv/bin/python -m ml.evaluate --weights \"$STORAGE_ROOT/models/v1.0.0-maskrcnn/weights.pt\" --test-split \"$STORAGE_ROOT/models/v1.0.0-maskrcnn/test_split.json\" --output-dir \"$STORAGE_ROOT/models/v1.0.0-maskrcnn/eval\"\n"
             ".venv/bin/uvicorn inference_service.app:create_inference_app --factory --host 0.0.0.0 --port 8090"],
            ["Windows Laptop PowerShell",
             "cd D:\\wind-turbine_crack-detection_model\n"
             ".\\scripts\\setup_windows_laptop.ps1 -StorageRoot \"D:\\wind-turbine_crack-detection_model\\ssd_storage\"\n"
             "# Edit .env: set ROVER_BASE_URL, INFERENCE_SERVICE_URL, GEMINI_API_KEY, DEFAULT_ADMIN_*\n"
             "$env:PYTHONPATH = \"D:\\wind-turbine_crack-detection_model\"\n"
             ".\\.venv\\Scripts\\python.exe -m backend.main"],
        ],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


if __name__ == "__main__":
    dest = Path(r"D:\wind-turbine_crack-detection_model\docs\PROJECT_STATUS_AND_REMAINING_WORK_REPORT.docx")
    build_report(dest)
    print(f"Saved: {dest} ({dest.stat().st_size} bytes)")
