"""Generate docs/shashi.docx containing tomorrow's GPU prompt and current .env secrets."""

from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor


def build_shashi_docx(project_root: Path) -> Path:
    env_src = project_root / ".env"
    if not env_src.is_file():
        raise FileNotFoundError(f"Expected .env at '{env_src}'.")

    docs_dir = project_root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(env_src, docs_dir / ".env")
    env_text = env_src.read_text(encoding="utf-8")

    doc = Document()
    title = doc.add_heading(
        "Wind Turbine Interior Blade Crack Detection — Tomorrow GPU Scale-Up Guide (shashi)",
        level=0,
    )
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    notice = doc.add_paragraph()
    nr = notice.add_run(
        "PRIVATE NOTICE: Both docs/shashi.docx and docs/.env contain local environment secrets "
        "and are excluded via .gitignore. Do not commit them to public repositories."
    )
    nr.bold = True
    nr.font.color.rgb = RGBColor(0x99, 0x1B, 0x1B)

    doc.add_heading("1. Copy-Paste Prompt for Tomorrow (Ryzen 7 + NVIDIA GPU Laptop)", level=1)
    prompt_text = (
        "We are continuing production scale-up for the Next-Generation AI Wind Turbine Blade Inspection System "
        "(specifically targeting **crack detection from the wind turbine blade interior** via our Raspberry Pi 4B + Arducam + ESP32 + PCA9685 rover).\n\n"
        "Current Verified State Already Completed:\n"
        "- Full 10.4727 GB verified real-world wind turbine blade dataset (14,578 valid images, 0 corrupt, 0 exact duplicates, 0.0 GB shortfall) is already downloaded in `<STORAGE_ROOT>/datasets/raw` with manifest.json/csv and 9,337 tiled 384x384 crops.\n"
        "- Interior blade adaptation is already implemented: CLAHE local contrast normalization, radial LED/vignetting/low-light augmentations, DTU taxonomy mapping (LE;CR=crack, LE;ER, SF;PO, VG;MT, LR;DA), foreground-weighted Focal+Dice loss, Alembic migrations (9ace6f1bdf1a), Inference /predict + MJPEG streaming, Backend /analyze-frame, ReportLab PDF reports, and compiled React dashboard (dashboard/dist).\n"
        "- Baseline CPU run v1.0.0-interior-unet (8 epochs, 400 tiles) achieved 100% frame_detection_accuracy and 0.5193 crack recall at 16.39 FPS on CPU, exported to ONNX & TorchScript.\n\n"
        "Your Tasks Today on This Ryzen 7 + NVIDIA CUDA GPU Laptop:\n"
        "1. Verify NVIDIA GPU + CUDA via `scripts/verify_hardware.py` and run `scripts/setup_windows_gpu.ps1 -StorageRoot \"<PATH_TO_COPIED_SSD_STORAGE>\"` (making sure CUDA-enabled PyTorch cu124 is installed and `.env` / `docs/.env` secrets are applied with updated STORAGE_ROOT & DATABASE_URL for this machine).\n"
        "2. Verify `alembic upgrade head` and `pytest -v` pass 100%.\n"
        "3. Train brand-new models strictly from scratch (`weights=None`, zero legacy crack weights) on the FULL 9,337-tile real dataset using CUDA AMP (`BF16`/`FP16`):\n"
        "   - Train `blade_crack_unet` for 60+ epochs at 512x512 (`--version v2.0.0-gpu-unet`).\n"
        "   - Train `blade_mask_rcnn` for 50+ epochs at 640x640 (`--version v2.0.0-gpu-maskrcnn`).\n"
        "4. Evaluate both models strictly on independent held-out test splits (`ml/evaluate.py`) — report exact honest metrics (overall_accuracy, frame_detection_accuracy, crack precision/recall/F1, mAP50, IoU, Dice, FPS) and select the highest-performing model targeting >=98% reliable detection accuracy (or identify if additional real interior Arducam frames from the rover are needed).\n"
        "5. Export the winning model to ONNX + TorchScript (+ TensorRT if trtexec is installed), register it as active in the DB, update ACTIVE_MODEL_WEIGHTS in `.env`, and launch the live GPU inference microservice (`port 8090`) + FastAPI backend (`port 8080`) connected to the Raspberry Pi Rover (`ROVER_BASE_URL` / `ROVER_CAM_STREAM_URL`) for live dual-stream inspection and PDF reporting."
    )
    p_prompt = doc.add_paragraph()
    rp = p_prompt.add_run(prompt_text)
    rp.font.size = Pt(10.5)

    doc.add_heading("2. Quick PowerShell Commands for Tomorrow (Ryzen 7 + NVIDIA GPU)", level=1)
    cmds = (
        "cd <PATH_TO_REPO>\\wind-turbine_crack-detection_model\n"
        "# 1. Copy docs\\.env to .env (and update STORAGE_ROOT / DATABASE_URL if drive letter differs)\n"
        "Copy-Item docs\\.env .env -Force\n"
        "# 2. Install CUDA PyTorch + GPU dependencies + verify GPU & Alembic\n"
        ".\\scripts\\setup_windows_gpu.ps1 -StorageRoot \"<PATH_TO_SSD_STORAGE>\"\n"
        "$env:PYTHONPATH = \".\"\n"
        ".\\.venv\\Scripts\\pytest.exe -v\n\n"
        "# 3. Full GPU Training on all 9,337+ real tiles (strictly from scratch)\n"
        ".\\.venv\\Scripts\\python.exe scripts\\scale_up_pipeline.py --skip-acquire --skip-validate --architecture blade_crack_unet --epochs 60 --image-size 512 --version v2.0.0-gpu-unet\n"
        ".\\.venv\\Scripts\\python.exe scripts\\scale_up_pipeline.py --skip-acquire --skip-validate --architecture blade_mask_rcnn --epochs 50 --image-size 640 --version v2.0.0-gpu-maskrcnn\n\n"
        "# 4. Launch Live Inference Microservice & Backend + Dashboard\n"
        ".\\.venv\\Scripts\\uvicorn.exe inference_service.app:create_inference_app --factory --host 0.0.0.0 --port 8090\n"
        ".\\.venv\\Scripts\\python.exe -m backend.main\n"
    )
    p_cmd = doc.add_paragraph()
    rc = p_cmd.add_run(cmds)
    rc.font.name = "Consolas"
    rc.font.size = Pt(9.5)

    doc.add_heading("3. Complete Current .env File With Secrets (Copied to docs/.env)", level=1)
    p_env = doc.add_paragraph()
    re_run = p_env.add_run(env_text)
    re_run.font.name = "Consolas"
    re_run.font.size = Pt(9)

    out_path = docs_dir / "shashi.docx"
    doc.save(str(out_path))
    return out_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = build_shashi_docx(root)
    print(f"Generated: {out} ({out.stat().st_size} bytes) | docs/.env exists: {(root / 'docs' / '.env').is_file()}")
