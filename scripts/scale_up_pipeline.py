"""End-to-end production scale-up orchestrator:
1. Verify SSD storage layout & run Alembic migrations
2. Acquire 10+ GB real-world wind turbine blade datasets
3. Validate integrity & deduplication across all acquired datasets
4. Discover multi-format annotations, tile 5K/8K imagery, train & evaluate CV models
5. Export ONNX/TorchScript & register dataset + model versions in SQLite/PostgreSQL DB
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from backend.db.models import DatasetVersionRecord, ModelVersionRecord
from backend.db.session import create_db_engine, init_db, make_session_factory
from config.settings import get_settings
from datasets.acquire import acquire_datasets
from datasets.validator import validate_dataset_directory
from ml.dataset_loader import discover_all_samples
from ml.evaluate import evaluate_model
from ml.export import export_model_formats
from ml.train import train_model
from storage.manager import StorageManager

DEFAULT_10GB_SOURCES = [
    "iliad_wtb_damage",
    "dtu_nordtank_annotations",
    "dtu_nordtank_mendeley",
    "yolo_wtb_surface_mendeley",
    "wtb_surfaces_highres_mendeley",
]


def register_in_db(
    manifest: Dict[str, Any],
    train_meta: Dict[str, Any] | None = None,
    eval_report: Dict[str, Any] | None = None,
) -> None:
    settings = get_settings()
    engine = create_db_engine(settings.DATABASE_URL)
    init_db(engine)
    SessionLocal = make_session_factory(engine)
    ds_version = f"ds-real-{round(manifest.get('actual_size_gb', 0), 2)}gb-{datetime.now(timezone.utc).strftime('%Y%m%d')}"

    with SessionLocal() as db:
        existing_ds = db.query(DatasetVersionRecord).filter(DatasetVersionRecord.version == ds_version).first()
        if existing_ds is None:
            db.add(
                DatasetVersionRecord(
                    version=ds_version,
                    total_images=int(manifest.get("total_images", 0)),
                    total_size_mb=round(float(manifest.get("actual_size_gb", 0.0)) * 1024.0, 2),
                    manifest_path=str(Path(settings.STORAGE_ROOT) / "datasets" / "manifest.json"),
                    metadata_json={
                        "actual_size_gb": manifest.get("actual_size_gb"),
                        "target_size_gb": manifest.get("target_size_gb"),
                        "sources": [s["dataset_id"] for s in manifest.get("sources", [])],
                    },
                )
            )

        if train_meta:
            m_ver = train_meta["model_version"]
            db.query(ModelVersionRecord).update({"is_active": False})
            existing_m = db.query(ModelVersionRecord).filter(ModelVersionRecord.version == m_ver).first()
            metrics_payload = dict(eval_report or {})
            metrics_payload["best_val_loss"] = train_meta.get("best_val_loss")
            metrics_payload["epochs_completed"] = train_meta.get("epochs_completed")
            if existing_m:
                existing_m.weights_path = train_meta["weights_path"]
                existing_m.dataset_version = ds_version
                existing_m.is_active = True
                existing_m.deployment_status = "active"
                existing_m.metrics_json = metrics_payload
            else:
                db.add(
                    ModelVersionRecord(
                        version=m_ver,
                        architecture=train_meta["architecture"],
                        dataset_version=ds_version,
                        weights_path=train_meta["weights_path"],
                        is_active=True,
                        deployment_status="active",
                        metrics_json=metrics_payload,
                    )
                )
        db.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale up wind turbine crack detection project to 10+ GB production.")
    parser.add_argument("--sources", nargs="*", default=DEFAULT_10GB_SOURCES)
    parser.add_argument("--skip-acquire", action="store_true")
    parser.add_argument("--skip-validate", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--architecture", default="blade_crack_unet")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--version", default="v1.0.0-prod")
    args = parser.parse_args()

    settings = get_settings()
    storage = StorageManager(
        root=settings.STORAGE_ROOT,
        warn_free_gb=settings.STORAGE_WARN_FREE_GB,
        min_free_gb=settings.STORAGE_MIN_FREE_GB,
    )
    storage.ensure_layout()
    storage.assert_ready_for_write()

    manifest_path = storage.path_for("datasets") / "manifest.json"
    if not args.skip_acquire or not manifest_path.is_file():
        manifest = acquire_datasets(
            storage_root=settings.STORAGE_ROOT,
            source_ids=args.sources,
            target_size_gb=10.0,
            max_workers=6,
        )
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if not args.skip_validate:
        val_report_path = storage.path_for("datasets") / "validation_report.json"
        validate_dataset_directory(storage.path_for("datasets/raw"), output_report_path=val_report_path)

    train_meta = None
    eval_report = None
    if not args.skip_train:
        discovered = discover_all_samples(storage.path_for("datasets/raw"))
        print(f"Discovered {len(discovered)} annotated samples across real datasets.")
        train_meta = train_model(
            dataset_root=storage.path_for("datasets/raw"),
            storage_root=settings.STORAGE_ROOT,
            architecture=args.architecture,
            epochs=args.epochs,
            image_size=args.image_size,
            max_samples=args.max_samples,
            model_version=args.version,
            requested_device=settings.COMPUTE_DEVICE,
        )
        model_dir = storage.path_for("models") / args.version
        eval_report = evaluate_model(
            weights_path=Path(train_meta["weights_path"]),
            test_split_json=model_dir / "test_split.json",
            output_dir=model_dir / "eval",
            requested_device=settings.COMPUTE_DEVICE,
        )
        export_model_formats(
            weights_path=Path(train_meta["weights_path"]),
            exports_dir=storage.path_for("exports"),
        )

    register_in_db(manifest, train_meta=train_meta, eval_report=eval_report)
    print(
        json.dumps(
            {
                "dataset_actual_gb": manifest.get("actual_size_gb"),
                "dataset_shortfall_gb": manifest.get("shortfall_gb"),
                "total_images": manifest.get("total_images"),
                "model_version": train_meta["model_version"] if train_meta else None,
                "eval_summary": {
                    k: eval_report.get(k)
                    for k in ("mAP50", "f1_score", "segmentation_iou", "dice_score", "fps")
                } if eval_report else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
