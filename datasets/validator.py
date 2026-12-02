"""Dataset integrity, corruption, exact-hash & scalable LSH perceptual-hash deduplication validator."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _validate_single_image(args: Tuple[Path, Path]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, str]], Optional[Tuple[str, imagehash.ImageHash]]]:
    path, raw_root = args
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
        parts = path.relative_to(raw_root).parts
        rec = {
            "relative_path": rel,
            "source_bucket": parts[0] if len(parts) > 1 else "root",
            "sha256": sha,
            "phash": str(ph),
            "format": fmt,
            "width": w,
            "height": h,
            "size_bytes": path.stat().st_size,
        }
        return (rec, None, (rel, ph))
    except Exception as exc:
        return (None, {"relative_path": rel, "error": str(exc)}, None)


def _find_near_duplicates_lsh(
    phash_entries: List[Tuple[str, imagehash.ImageHash]],
    phash_threshold: int,
) -> List[Dict[str, Any]]:
    """Scalable O(N) multi-band LSH pHash near-duplicate detector."""
    n = len(phash_entries)
    if n <= 1500:
        pairs: List[Dict[str, Any]] = []
        for i in range(n):
            p1, h1 = phash_entries[i]
            for j in range(i + 1, n):
                p2, h2 = phash_entries[j]
                dist = int(h1 - h2)
                if dist <= phash_threshold:
                    pairs.append({"file_a": p1, "file_b": p2, "hamming_distance": dist})
        return pairs

    # 4 bands of 4 hex chars (16 bits each) across the 64-bit pHash string
    buckets: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    for idx, (_rel, ph) in enumerate(phash_entries):
        hex_str = str(ph).ljust(16, "0")[:16]
        for band in range(4):
            buckets[(band, hex_str[band * 4 : (band + 1) * 4])].append(idx)

    seen_pairs: set[Tuple[int, int]] = set()
    pairs = []
    for idxs in buckets.values():
        if len(idxs) < 2 or len(idxs) > 256:
            continue
        for a_i in range(len(idxs)):
            i = idxs[a_i]
            p1, h1 = phash_entries[i]
            for b_i in range(a_i + 1, len(idxs)):
                j = idxs[b_i]
                key = (min(i, j), max(i, j))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                p2, h2 = phash_entries[j]
                dist = int(h1 - h2)
                if dist <= phash_threshold:
                    pairs.append({"file_a": p1, "file_b": p2, "hamming_distance": dist})
    return pairs


def validate_dataset_directory(
    raw_root: Path,
    output_report_path: Path | None = None,
    phash_threshold: int = 4,
    max_workers: int = 8,
) -> Dict[str, Any]:
    """Verify image integrity, formats, resolutions, exact duplicates, and near duplicates."""
    raw_root = Path(raw_root)
    image_paths = sorted(
        p for p in raw_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    valid_records: List[Dict[str, Any]] = []
    corrupted_files: List[Dict[str, str]] = []
    sha256_groups: Dict[str, List[str]] = defaultdict(list)
    phash_entries: List[Tuple[str, imagehash.ImageHash]] = []
    formats: Counter[str] = Counter()
    resolutions: List[Tuple[int, int]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for rec, err, ph_entry in pool.map(_validate_single_image, [(p, raw_root) for p in image_paths]):
            if err is not None:
                corrupted_files.append(err)
            elif rec is not None and ph_entry is not None:
                valid_records.append(rec)
                sha256_groups[rec["sha256"]].append(rec["relative_path"])
                phash_entries.append(ph_entry)
                formats[rec["format"]] += 1
                resolutions.append((rec["width"], rec["height"]))

    exact_duplicates = {
        sha: paths for sha, paths in sha256_groups.items() if len(paths) > 1
    }
    near_duplicate_pairs = _find_near_duplicates_lsh(phash_entries, phash_threshold)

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
