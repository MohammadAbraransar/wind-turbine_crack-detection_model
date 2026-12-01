"""Image quality filtering, preprocessing, augmentation, and leakage-free grouped splitting."""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def compute_image_quality(image_bgr: np.ndarray) -> Dict[str, float]:
    """Compute sharpness (Laplacian variance) and mean luminance without modifying originals."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_luma = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    return {
        "laplacian_variance": round(blur_score, 3),
        "mean_brightness": round(mean_luma, 3),
        "contrast_std": round(contrast_std, 3),
    }


def resize_with_letterbox(
    image_bgr: np.ndarray,
    target_size: int = 640,
    pad_value: int = 114,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize keeping aspect ratio and pad to square target_size x target_size."""
    h, w = image_bgr.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    pad_w = target_size - new_w
    pad_h = target_size - new_h
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value)
    )
    return padded, scale, (left, top)


def augment_blade_image(
    image_bgr: np.ndarray,
    bboxes_xyxy: Optional[List[List[float]]] = None,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, List[List[float]]]:
    """Physically plausible wind-turbine surface augmentations (preserves geometry)."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    img = image_bgr.copy()
    h, w = img.shape[:2]
    boxes = [list(b) for b in (bboxes_xyxy or [])]

    # Horizontal flip (valid for blade surface symmetry)
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
        boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]

    # Brightness / contrast jitter
    alpha = rng.uniform(0.85, 1.15)
    beta = rng.uniform(-18.0, 18.0)
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # Mild sensor noise
    if rng.random() < 0.35:
        noise = np_rng.normal(0.0, 4.5, size=img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Mild motion/defocus blur (simulates drone/rover focus variation)
    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=0.6)

    return img, boxes


def grouped_leakage_free_split(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    exclude_synthetic_from_test: bool = True,
) -> Dict[str, Any]:
    """Split dataset by group_id (turbine/video/session/phash cluster) to prevent leakage."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        gid = str(rec.get("group_id") or rec.get("session_id") or rec.get("file_name"))
        grouped[gid].append(rec)

    real_groups: List[str] = []
    synth_groups: List[str] = []
    for gid, items in grouped.items():
        has_synth = any(it.get("source_type") == "supplementary_synthetic" for it in items)
        if exclude_synthetic_from_test and has_synth:
            synth_groups.append(gid)
        else:
            real_groups.append(gid)

    rng = random.Random(seed)
    rng.shuffle(real_groups)
    rng.shuffle(synth_groups)

    n_real = len(real_groups)
    n_test = max(1, int(round(n_real * test_ratio))) if n_real >= 3 else 0
    n_val = max(1, int(round(n_real * val_ratio))) if n_real >= 2 else 0
    if n_test + n_val >= n_real and n_real > 0:
        n_test = min(n_test, max(0, n_real - 1))
        n_val = min(n_val, max(0, n_real - n_test - 1))

    test_gids = set(real_groups[:n_test])
    val_gids = set(real_groups[n_test : n_test + n_val])
    train_gids = set(real_groups[n_test + n_val :]) | set(synth_groups)

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for gid, items in grouped.items():
        if gid in test_gids:
            splits["test"].extend(items)
        elif gid in val_gids:
            splits["val"].extend(items)
        else:
            splits["train"].extend(items)

    # Verify zero group overlap across splits
    assert len(train_gids & val_gids) == 0
    assert len(train_gids & test_gids) == 0
    assert len(val_gids & test_gids) == 0

    class_dist = {}
    for split_name, items in splits.items():
        c = Counter()
        for it in items:
            for ann in it.get("annotations", []):
                c[ann["class_name"]] += 1
        class_dist[split_name] = dict(c)

    return {
        "seed": seed,
        "methodology": "Deterministic Group-Shuffle Split (grouped by turbine/video/session/phash_cluster; supplementary_synthetic excluded from independent test set)",
        "ratios_requested": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "counts": {k: len(v) for k, v in splits.items()},
        "group_counts": {
            "train": len(train_gids),
            "val": len(val_gids),
            "test": len(test_gids),
        },
        "class_distribution": class_dist,
        "splits": splits,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def materialize_splits(
    split_result: Dict[str, Any],
    source_image_root: Path,
    splits_output_root: Path,
) -> Path:
    """Write split manifests and copy (never delete) images into train/val/test folders."""
    splits_output_root = Path(splits_output_root)
    for split_name, items in split_result["splits"].items():
        split_dir = splits_output_root / split_name / "images"
        split_dir.mkdir(parents=True, exist_ok=True)
        for rec in items:
            src = Path(rec.get("abs_path") or (Path(source_image_root) / rec["file_name"]))
            if src.exists():
                dst = split_dir / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)

    summary = {k: v for k, v in split_result.items() if k != "splits"}
    summary["split_records"] = {
        k: [{"file_name": r["file_name"], "group_id": r.get("group_id"), "annotations": r.get("annotations", [])} for r in v]
        for k, v in split_result["splits"].items()
    }
    out_file = splits_output_root / "split_manifest.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_file
