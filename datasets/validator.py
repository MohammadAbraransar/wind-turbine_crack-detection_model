"""Dataset integrity, corruption, exact-hash & perceptual-hash deduplication validator."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import imagehash
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 512), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_dataset_directory(
    raw_root: Path,
    output_report_path: Path | None = None,
    phash_threshold: int = 4,
) -> Dict[str, Any]:
    """Verify image integrity, formats, resolutions, exact duplicates, and near duplicates."""
    raw_root = Path(raw_root)
    valid_records: List[Dict[str, Any]] = []
    corrupted_files: List[Dict[str, str]] = []
    sha256_groups: Dict[str, List[str]] = defaultdict(list)
    phash_entries: List[tuple[str, imagehash.ImageHash]] = []
    formats = Counter()
    resolutions: List[tuple[int, int]] = []

    for path in sorted(raw_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = str(path.relative_to(raw_root))
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im2:
                im2.load()
                fmt = (im2.format or path.suffix.lstrip(".")).upper()
                w, h = im2.size
                ph = imagehash.phash(im2.convert("RGB"))

            arr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if arr is None or arr.size == 0:
                raise ValueError("OpenCV failed to decode image array.")

            sha = compute_sha256(path)
            sha256_groups[sha].append(rel)
            phash_entries.append((rel, ph))
            formats[fmt] += 1
            resolutions.append((w, h))

            valid_records.append(
                {
                    "relative_path": rel,
                    "source_bucket": path.relative_to(raw_root).parts[0] if len(path.relative_to(raw_root).parts) > 1 else "root",
                    "sha256": sha,
                    "phash": str(ph),
                    "format": fmt,
                    "width": w,
                    "height": h,
                    "size_bytes": path.stat().st_size,
                }
            )
        except Exception as exc:
            corrupted_files.append({"relative_path": rel, "error": str(exc)})

    exact_duplicates = {
        sha: paths for sha, paths in sha256_groups.items() if len(paths) > 1
    }

    # Perceptual duplicate clustering (greedy union by Hamming distance <= phash_threshold)
    near_duplicate_pairs: List[Dict[str, Any]] = []
    # Cap quadratic check cleanly if huge by bucketing prefix or checking up to 5000 items directly
    n = len(phash_entries)
    if n <= 5000:
        for i in range(n):
            p1, h1 = phash_entries[i]
            for j in range(i + 1, n):
                p2, h2 = phash_entries[j]
                dist = int(h1 - h2)
                if dist <= phash_threshold:
                    near_duplicate_pairs.append(
                        {"file_a": p1, "file_b": p2, "hamming_distance": dist}
                    )

    res_stats = {}
    if resolutions:
        ws = [r[0] for r in resolutions]
        hs = [r[1] for r in resolutions]
        res_stats = {
            "min_width": min(ws),
            "max_width": max(ws),
            "min_height": min(hs),
            "max_height": max(hs),
            "mean_width": round(sum(ws) / len(ws), 1),
            "mean_height": round(sum(hs) / len(hs), 1),
        }

    report = {
        "scanned_root": str(raw_root),
        "valid_image_count": len(valid_records),
        "corrupted_image_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "exact_duplicate_groups": len(exact_duplicates),
        "exact_duplicates": exact_duplicates,
        "near_duplicate_pair_count": len(near_duplicate_pairs),
        "near_duplicate_pairs_sample": near_duplicate_pairs[:50],
        "format_distribution": dict(formats),
        "resolution_summary": res_stats,
        "records": valid_records,
    }

    if output_report_path is not None:
        output_report_path = Path(output_report_path)
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        output_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
