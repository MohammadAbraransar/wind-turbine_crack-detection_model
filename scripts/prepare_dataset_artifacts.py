"""Materialize unified COCO/YOLO annotations, leakage-free splits, and interior-augmented samples."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import cv2

from datasets.annotations import (
    create_dataset_version_snapshot,
    export_to_coco_json,
    export_to_yolo_labels,
)
from datasets.preprocess import (
    apply_interior_clahe,
    augment_blade_image,
    grouped_leakage_free_split,
    tile_high_res_records,
)
from datasets.taxonomy import CANONICAL_CLASSES
from ml.dataset_loader import discover_all_samples


def prepare_artifacts(dataset_root: Path, tile_size: int = 384, seed: int = 42) -> Dict[str, Any]:
    dataset_root = Path(dataset_root)
    raw_dir = dataset_root / "raw"
    tiles_dir = dataset_root / "processed" / f"tiles_{tile_size}"
    ann_dir = dataset_root / "annotated"
    splits_dir = dataset_root / "splits"
    aug_dir = dataset_root / "augmented"

    samples = discover_all_samples(raw_dir)
    tiled = tile_high_res_records(samples, tiles_output_dir=tiles_dir, tile_size=tile_size, overlap=0.15, seed=seed)

    # Ensure every record has a materialized image path (tiles_dir for tiled, raw for small)
    for rec in tiled:
        rec["abs_path"] = rec["image_path"]

    # 1. Populate annotated/
    ann_dir.mkdir(parents=True, exist_ok=True)
    coco_path = ann_dir / "unified_annotations.coco.json"
    export_to_coco_json(tiled, coco_path)
    yolo_count = export_to_yolo_labels(tiled, ann_dir / "yolo_labels")
    yaml_lines = [
        f"path: {splits_dir}",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        f"nc: {len(CANONICAL_CLASSES)}",
        "names:",
    ] + [f"  {idx}: {name}" for idx, name in enumerate(CANONICAL_CLASSES)]
    (ann_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    create_dataset_version_snapshot(
        ann_dir,
        version_tag="v1.0.0-real-10gb",
        notes=f"Unified canonical annotations for {len(samples)} raw -> {len(tiled)} tiled samples.",
    )

    # 2. Populate splits/{train,val,test}/{images,labels} + split_manifest.json
    split_res = grouped_leakage_free_split(tiled, seed=seed)
    for split_name, items in split_res["splits"].items():
        img_out = splits_dir / split_name / "images"
        lbl_out = splits_dir / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        export_to_yolo_labels(items, lbl_out)
        for rec in items:
            src = Path(rec["image_path"])
            if src.is_file():
                dst = img_out / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)

    summary = {k: v for k, v in split_res.items() if k != "splits"}
    summary["split_records"] = {
        k: [{"file_name": r["file_name"], "group_id": r.get("group_id"), "annotations": r.get("annotations", [])} for r in v]
        for k, v in split_res["splits"].items()
    }
    (splits_dir / "split_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 3. Populate augmented/ (strictly from train split only — never val/test!)
    aug_img_dir = aug_dir / "images"
    aug_lbl_dir = aug_dir / "labels"
    aug_img_dir.mkdir(parents=True, exist_ok=True)
    aug_lbl_dir.mkdir(parents=True, exist_ok=True)

    rare_classes = {"crack", "delamination", "leading_edge_erosion", "trailing_edge_damage", "surface_scratches"}
    train_items = split_res["splits"]["train"]
    aug_targets = [
        r for r in train_items if any(a["class_name"] in rare_classes for a in r.get("annotations", []))
    ]
    # Also include up to 150 general damage train items for diversity
    other_train = [
        r for r in train_items if not any(a["class_name"] in rare_classes for a in r.get("annotations", []))
    ][:150]
    aug_records: List[Dict[str, Any]] = []

    for idx, rec in enumerate(aug_targets + other_train):
        src = Path(rec["image_path"])
        img_bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        boxes = [list(a["bbox_xyxy"]) for a in rec.get("annotations", [])]
        aug_bgr, aug_boxes = augment_blade_image(img_bgr, boxes, seed=seed + idx, interior_lighting=True)
        aug_bgr = apply_interior_clahe(aug_bgr)

        aug_name = f"{src.stem}_intaug.jpg"
        aug_path = aug_img_dir / aug_name
        cv2.imwrite(str(aug_path), aug_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        h, w = aug_bgr.shape[:2]
        new_anns = []
        for ann, bx in zip(rec.get("annotations", []), aug_boxes):
            x1, y1, x2, y2 = bx
            if x2 > x1 and y2 > y1:
                new_anns.append(
                    {
                        "class_name": ann["class_name"],
                        "class_id": ann["class_id"],
                        "bbox_xyxy": [max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)],
                    }
                )
        aug_records.append(
            {
                "file_name": aug_name,
                "width": w,
                "height": h,
                "group_id": rec.get("group_id"),
                "annotations": new_anns,
            }
        )

    export_to_yolo_labels(aug_records, aug_lbl_dir)
    (aug_dir / "augmented_manifest.json").write_text(
        json.dumps(
            {
                "augmented_count": len(aug_records),
                "source_split": "train_only_zero_leakage",
                "transforms": ["horizontal_flip", "interior_led_vignette", "low_light_jitter", "sensor_noise", "clahe"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "raw_annotated_samples": len(samples),
        "tiled_samples": len(tiled),
        "annotated_yolo_files": yolo_count,
        "split_counts": split_res["counts"],
        "augmented_train_samples": len(aug_records),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--tile-size", type=int, default=384)
    args = parser.parse_args()
    print(json.dumps(prepare_artifacts(Path(args.dataset_root), tile_size=args.tile_size), indent=2))
