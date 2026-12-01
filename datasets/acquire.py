"""Real-world wind turbine blade dataset acquisition and manifest generator."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from PIL import Image

from datasets.catalog import DatasetSourceSpec, VERIFIED_DATASET_SOURCES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ANNOTATION_EXTENSIONS = {".txt", ".xml", ".json", ".yaml", ".yml"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_stream(url: str, dest: Path, timeout: int = 60) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 512):
                if chunk:
                    fh.write(chunk)
                    total += len(chunk)
    return total


def _acquire_github_archive(repo_slug: str, raw_dir: Path) -> Dict[str, Any]:
    """Download default branch ZIP archive from GitHub (main -> master fallback)."""
    for branch in ("main", "master"):
        url = f"https://github.com/{repo_slug}/archive/refs/heads/{branch}.zip"
        zip_path = raw_dir / f"{repo_slug.replace('/', '_')}_{branch}.zip"
        try:
            bytes_dl = _download_stream(url, zip_path, timeout=90)
            extract_dir = raw_dir / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
            return {
                "status": "downloaded",
                "resolved_url": url,
                "archive_path": str(zip_path),
                "extracted_path": str(extract_dir),
                "bytes_downloaded": bytes_dl,
            }
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                continue
            return {"status": "failed", "resolved_url": url, "error": str(exc)}
        except Exception as exc:
            return {"status": "failed", "resolved_url": url, "error": str(exc)}
    return {"status": "failed", "error": f"Neither main nor master branch found for {repo_slug}."}


def _acquire_mendeley_dataset(ref: str, raw_dir: Path, max_files: Optional[int] = None) -> Dict[str, Any]:
    """Query Mendeley Data public API for dataset files and download them with SHA-256 verification."""
    dataset_id, _, _version = ref.partition(":")
    api_url = f"https://data.mendeley.com/public-api/datasets/{dataset_id}"
    try:
        resp = requests.get(api_url, timeout=30, headers={"Accept": "application/json"})
        resp.raise_for_status()
        payload = resp.json()
        files = payload.get("files") if isinstance(payload, dict) else payload
        if not isinstance(files, list):
            return {"status": "failed", "resolved_url": api_url, "error": "Unexpected Mendeley API response."}

        downloaded = []
        total_bytes = 0
        checksum_failures = 0
        target_files = files[:max_files] if max_files is not None else files
        for item in target_files:
            filename = item.get("filename") or f"{item.get('id', 'file')}.bin"
            content_details = item.get("content_details") or {}
            dl_url = content_details.get("download_url")
            expected_sha = content_details.get("sha256_hash")
            if not dl_url:
                continue
            out_path = raw_dir / filename
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not out_path.exists():
                b = _download_stream(dl_url, out_path, timeout=180)
            else:
                b = out_path.stat().st_size
            if expected_sha and _sha256_file(out_path).lower() != expected_sha.lower():
                checksum_failures += 1
            total_bytes += b
            downloaded.append(str(out_path))
            if out_path.suffix.lower() == ".zip":
                extract_dir = raw_dir / f"extracted_{out_path.stem}"
                extract_dir.mkdir(parents=True, exist_ok=True)
                try:
                    with zipfile.ZipFile(out_path, "r") as zf:
                        zf.extractall(extract_dir)
                except zipfile.BadZipFile:
                    pass

        return {
            "status": "downloaded" if downloaded else "unavailable",
            "resolved_url": api_url,
            "files_available_remote": len(files),
            "files_downloaded": len(downloaded),
            "checksum_failures": checksum_failures,
            "bytes_downloaded": total_bytes,
        }
    except Exception as exc:
        return {"status": "failed", "resolved_url": api_url, "error": str(exc)}


def _inspect_directory_stats(root: Path) -> Dict[str, Any]:
    """Scan downloaded directory for exact file counts, bytes, and resolution range."""
    total_bytes = 0
    image_count = 0
    video_count = 0
    annotation_count = 0
    widths: List[int] = []
    heights: List[int] = []
    corrupted = 0

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        total_bytes += p.stat().st_size
        ext = p.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            image_count += 1
            try:
                with Image.open(p) as im:
                    w, h = im.size
                    widths.append(w)
                    heights.append(h)
            except Exception:
                corrupted += 1
        elif ext in VIDEO_EXTENSIONS:
            video_count += 1
        elif ext in ANNOTATION_EXTENSIONS:
            annotation_count += 1

    res_summary = "none"
    if widths and heights:
        res_summary = f"{min(widths)}x{min(heights)} to {max(widths)}x{max(heights)}"

    return {
        "total_bytes": total_bytes,
        "size_mb": round(total_bytes / (1024**2), 3),
        "image_count": image_count,
        "video_count": video_count,
        "annotation_file_count": annotation_count,
        "resolution_range": res_summary,
        "corrupted_images_detected": corrupted,
    }


def acquire_datasets(
    storage_root: Path,
    source_ids: Optional[List[str]] = None,
    mendeley_max_files: Optional[int] = None,
) -> Dict[str, Any]:
    """Download selected dataset sources into STORAGE_ROOT/datasets/raw and write manifest."""
    raw_base = Path(storage_root) / "datasets" / "raw"
    raw_base.mkdir(parents=True, exist_ok=True)
    manifest_dir = Path(storage_root) / "datasets"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    selected = [
        s for s in VERIFIED_DATASET_SOURCES if source_ids is None or s.source_id in source_ids
    ]

    entries: List[Dict[str, Any]] = []
    for spec in selected:
        src_dir = raw_base / spec.source_id
        src_dir.mkdir(parents=True, exist_ok=True)
        dl_date = datetime.now(timezone.utc).isoformat()

        if spec.download_method == "github_archive":
            dl_result = _acquire_github_archive(spec.download_ref, src_dir)
        elif spec.download_method == "mendeley_api":
            dl_result = _acquire_mendeley_dataset(
                spec.download_ref, src_dir, max_files=mendeley_max_files
            )
        elif spec.download_method == "kaggle":
            if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
                dl_result = {
                    "status": "skipped_missing_credentials",
                    "error": "Set KAGGLE_USERNAME and KAGGLE_KEY in .env to download Kaggle datasets.",
                }
            else:
                dl_result = {
                    "status": "manual_slug_required",
                    "error": "Install kaggle CLI and specify exact owner/dataset slug.",
                }
        else:
            dl_result = {"status": "unsupported_method", "error": spec.download_method}

        stats = _inspect_directory_stats(src_dir)
        entry = {
            "dataset_id": spec.source_id,
            "dataset_name": spec.name,
            "source_url": spec.source_url,
            "author_or_publisher": spec.author_or_publisher,
            "publication_date": spec.publication_date,
            "download_date": dl_date,
            "license": spec.license_info,
            "source_type": spec.source_type,
            "defect_categories": spec.defect_categories,
            "available_annotations": spec.expected_annotations,
            "local_path": str(src_dir),
            "acquisition": dl_result,
            "dataset_size_bytes": stats["total_bytes"],
            "dataset_size_mb": stats["size_mb"],
            "image_count": stats["image_count"],
            "video_count": stats["video_count"],
            "annotation_file_count": stats["annotation_file_count"],
            "resolution": stats["resolution_range"],
            "data_quality": "verified_clean" if stats["corrupted_images_detected"] == 0 and stats["image_count"] > 0 else "check_required",
            "integrity_status": dl_result.get("status", "unknown"),
        }
        entries.append(entry)

    total_bytes = sum(e["dataset_size_bytes"] for e in entries)
    total_images = sum(e["image_count"] for e in entries)
    total_videos = sum(e["video_count"] for e in entries)
    target_bytes = 10 * (1024**3)
    shortfall_bytes = max(0, target_bytes - total_bytes)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "storage_root": str(storage_root),
        "target_size_gb": 10.0,
        "actual_size_gb": round(total_bytes / (1024**3), 4),
        "shortfall_gb": round(shortfall_bytes / (1024**3), 4),
        "total_images": total_images,
        "total_videos": total_videos,
        "sources": entries,
    }

    manifest_json = manifest_dir / "manifest.json"
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    manifest_csv = manifest_dir / "manifest.csv"
    if entries:
        fieldnames = [
            "dataset_id",
            "dataset_name",
            "source_url",
            "author_or_publisher",
            "publication_date",
            "download_date",
            "license",
            "source_type",
            "dataset_size_mb",
            "image_count",
            "video_count",
            "resolution",
            "integrity_status",
            "data_quality",
        ]
        with manifest_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for e in entries:
                writer.writerow(e)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire real wind turbine blade datasets.")
    parser.add_argument("--storage-root", required=True, help="Configured STORAGE_ROOT path.")
    parser.add_argument(
        "--sources",
        nargs="*",
        default=None,
        help="Optional list of source_ids from catalog.py.",
    )
    parser.add_argument(
        "--mendeley-max-files",
        type=int,
        default=None,
        help="Optional cap on Mendeley files per dataset (useful for smoke runs).",
    )
    args = parser.parse_args()
    result = acquire_datasets(
        Path(args.storage_root),
        source_ids=args.sources,
        mendeley_max_files=args.mendeley_max_files,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
