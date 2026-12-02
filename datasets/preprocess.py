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


def apply_interior_clahe(image_bgr: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Enhance local contrast of hairline cracks under uneven internal rover LED lighting."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def augment_blade_image(
    image_bgr: np.ndarray,
    bboxes_xyxy: Optional[List[List[float]]] = None,
    seed: Optional[int] = None,
    interior_lighting: bool = True,
) -> Tuple[np.ndarray, List[List[float]]]:
    """Physically plausible wind-turbine blade & interior-cavity augmentations (preserves geometry)."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    img = image_bgr.copy()
    h, w = img.shape[:2]
    boxes = [list(b) for b in (bboxes_xyxy or [])]

    # Horizontal flip (valid for blade surface symmetry)
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
        boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]

    # Interior rover LED / low-light radial vignetting & shadow falloff
    if interior_lighting and rng.random() < 0.55:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = rng.uniform(0.25 * w, 0.75 * w)
        cy = rng.uniform(0.25 * h, 0.75 * h)
        sigma = rng.uniform(0.45, 0.95) * max(w, h)
        dist2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, 2.0 * sigma * sigma)
        beam = rng.uniform(0.45, 0.85) + (1.0 - rng.uniform(0.45, 0.85)) * np.exp(-dist2)
        img = np.clip(img.astype(np.float32) * beam[..., None], 0, 255).astype(np.uint8)

    # Brightness / contrast jitter (simulates dark interior cavity vs close LED illumination)
    alpha = rng.uniform(0.75, 1.25)
    beta = rng.uniform(-28.0, 22.0)
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # Mild sensor noise
    if rng.random() < 0.35:
        noise = np_rng.normal(0.0, 5.0, size=img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Mild motion/defocus blur (simulates rover travel / AF settling)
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


def tile_high_res_records(
    records: List[Dict[str, Any]],
    tiles_output_dir: Path,
    tile_size: int = 640,
    overlap: float = 0.15,
    min_box_px: float = 4.0,
    max_empty_tile_ratio: float = 0.25,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Slice ultra-high-resolution drone images into overlapping tiles without losing hairline cracks.

    Preserves parent `group_id` on every generated tile so train/val/test splits remain leak-free.
    """
    tiles_output_dir = Path(tiles_output_dir)
    tiles_output_dir.mkdir(parents=True, exist_ok=True)
    stride = max(64, int(round(tile_size * (1.0 - overlap))))
    rng = random.Random(seed)
    tiled_records: List[Dict[str, Any]] = []

    for rec in records:
        img_path = Path(rec["image_path"])
        if not img_path.is_file():
            continue
        w = int(rec.get("width", 0))
        h = int(rec.get("height", 0))
        # Images already at or below tile_size * 1.25 do not need tiling
        if w <= int(tile_size * 1.25) and h <= int(tile_size * 1.25):
            tiled_records.append(rec)
            continue

        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        ih, iw = img_bgr.shape[:2]
        anns = rec.get("annotations", [])
        parent_gid = rec.get("group_id") or img_path.stem

        xs = list(range(0, max(1, iw - tile_size + 1), stride))
        if xs[-1] + tile_size < iw:
            xs.append(max(0, iw - tile_size))
        ys = list(range(0, max(1, ih - tile_size + 1), stride))
        if ys[-1] + tile_size < ih:
            ys.append(max(0, ih - tile_size))

        pos_tiles: List[Tuple[int, int, List[Dict[str, Any]]]] = []
        empty_tiles: List[Tuple[int, int]] = []

        for ty in ys:
            for tx in xs:
                tx2 = min(iw, tx + tile_size)
                ty2 = min(ih, ty + tile_size)
                tile_anns: List[Dict[str, Any]] = []
                for ann in anns:
                    bx1, by1, bx2, by2 = ann["bbox_xyxy"]
                    ix1 = max(float(tx), bx1)
                    iy1 = max(float(ty), by1)
                    ix2 = min(float(tx2), bx2)
                    iy2 = min(float(ty2), by2)
                    if (ix2 - ix1) >= min_box_px and (iy2 - iy1) >= min_box_px:
                        new_ann: Dict[str, Any] = {
                            "class_name": ann["class_name"],
                            "class_id": ann["class_id"],
                            "bbox_xyxy": [ix1 - tx, iy1 - ty, ix2 - tx, iy2 - ty],
                        }
                        if ann.get("polygon"):
                            clipped_poly = [
                                [min(float(tx2 - tx), max(0.0, px - tx)), min(float(ty2 - ty), max(0.0, py - ty))]
                                for px, py in ann["polygon"]
                            ]
                            new_ann["polygon"] = clipped_poly
                        tile_anns.append(new_ann)
                if tile_anns:
                    pos_tiles.append((tx, ty, tile_anns))
                else:
                    empty_tiles.append((tx, ty))

        max_empty = max(1, int(round(len(pos_tiles) * max_empty_tile_ratio))) if pos_tiles else 2
        if len(empty_tiles) > max_empty:
            empty_tiles = rng.sample(empty_tiles, max_empty)

        chosen = pos_tiles + [(tx, ty, []) for tx, ty in empty_tiles]
        for tx, ty, tile_anns in chosen:
            tx2 = min(iw, tx + tile_size)
            ty2 = min(ih, ty + tile_size)
            crop = img_bgr[ty:ty2, tx:tx2]
            if crop.shape[0] != tile_size or crop.shape[1] != tile_size:
                crop = cv2.copyMakeBorder(
                    crop,
                    0,
                    max(0, tile_size - crop.shape[0]),
                    0,
                    max(0, tile_size - crop.shape[1]),
                    cv2.BORDER_CONSTANT,
                    value=(114, 114, 114),
                )
            tile_name = f"{img_path.stem}_x{tx}_y{ty}.jpg"
            tile_path = tiles_output_dir / tile_name
            if not tile_path.exists():
                cv2.imwrite(str(tile_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            tiled_records.append(
                {
                    "file_name": tile_name,
                    "image_path": str(tile_path),
                    "width": tile_size,
                    "height": tile_size,
                    "group_id": parent_gid,
                    "source_type": rec.get("source_type", "real_drone_inspection"),
                    "annotations": tile_anns,
                }
            )

    return tiled_records
