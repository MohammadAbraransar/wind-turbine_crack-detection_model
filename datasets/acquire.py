"""Real-world wind turbine blade dataset acquisition and manifest generator."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from PIL import Image

from datasets.catalog import DatasetSourceSpec, VERIFIED_DATASET_SOURCES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ANNOTATION_EXTENSIONS = {".txt", ".xml", ".json", ".yaml", ".yml"}

_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, */*",
}

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(_HTTP_HEADERS)
        _THREAD_LOCAL.session = sess
    return sess


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_stream(
    url: str,
    dest: Path,
    timeout: int = 120,
    retries: int = 3,
    expected_size: Optional[int] = None,
) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    last_exc: Optional[Exception] = None

    for attempt in range(1, retries + 1):
        try:
            sess = _get_session()
            existing_part = part_path.stat().st_size if part_path.exists() else 0
            headers = {}
            mode = "wb"
            if existing_part > 0 and (expected_size is None or existing_part < expected_size):
                headers["Range"] = f"bytes={existing_part}-"
                mode = "ab"

            with sess.get(url, stream=True, timeout=timeout, allow_redirects=True, headers=headers) as resp:
                if resp.status_code == 416:
                    # Range not satisfiable; restart fresh
                    part_path.unlink(missing_ok=True)
                    existing_part = 0
                    mode = "wb"
                    resp2 = sess.get(url, stream=True, timeout=timeout, allow_redirects=True)
                    resp2.raise_for_status()
                    with resp2:
                        total = 0
                        with part_path.open("wb") as fh:
                            for chunk in resp2.iter_content(chunk_size=1024 * 1024):
                                if chunk:
                                    fh.write(chunk)
                                    total += len(chunk)
                else:
                    if resp.status_code == 200 and mode == "ab":
                        # Server ignored Range header; overwrite
                        mode = "wb"
                        existing_part = 0
                    resp.raise_for_status()
                    total = existing_part
                    with part_path.open(mode) as fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                fh.write(chunk)
                                total += len(chunk)

            if expected_size and total != expected_size:
                raise IOError(f"Incomplete download for {dest.name}: got {total} bytes, expected {expected_size}")
            part_path.replace(dest)
            return total
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(min(8.0, 1.5 * attempt))
    raise RuntimeError(f"Failed downloading {url} after {retries} attempts: {last_exc}") from last_exc


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> None:
    marker = extract_dir / f".{zip_path.name}.extracted.ok"
    if marker.is_file():
        return
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        marker.write_text("ok", encoding="utf-8")
    except zipfile.BadZipFile:
        pass


def _acquire_github_archive(repo_slug: str, raw_dir: Path) -> Dict[str, Any]:
    """Download default branch ZIP archive from GitHub (main -> master fallback)."""
    for branch in ("main", "master"):
        url = f"https://github.com/{repo_slug}/archive/refs/heads/{branch}.zip"
        zip_path = raw_dir / f"{repo_slug.replace('/', '_')}_{branch}.zip"
        extract_dir = raw_dir / "extracted"
        try:
            if zip_path.is_file() and zip_path.stat().st_size > 0:
                bytes_dl = zip_path.stat().st_size
            else:
                bytes_dl = _download_stream(url, zip_path, timeout=120)
            _safe_extract_zip(zip_path, extract_dir)
            return {
                "status": "downloaded",
                "resolved_url": url,
                "archive_path": str(zip_path),
                "extracted_path": str(extract_dir),
                "bytes_downloaded": bytes_dl,
            }
        except Exception as exc:
            if "404" in str(exc):
                continue
            return {"status": "failed", "resolved_url": url, "error": str(exc)}
    return {"status": "failed", "error": f"Neither main nor master branch found for {repo_slug}."}


def _download_mendeley_item(item: Dict[str, Any], raw_dir: Path) -> Tuple[str, int, bool]:
    filename = item.get("filename") or f"{item.get('id', 'file')}.bin"
    content_details = item.get("content_details") or {}
    dl_url = content_details.get("download_url")
    expected_sha = content_details.get("sha256_hash")
    expected_size = content_details.get("size")
    if not dl_url:
        return ("", 0, False)

    out_path = raw_dir / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)

    need_dl = True
    if out_path.is_file():
        actual_size = out_path.stat().st_size
        if expected_size is None or actual_size == int(expected_size):
            if expected_sha:
                if _sha256_file(out_path).lower() == expected_sha.lower():
                    need_dl = False
            elif actual_size > 0:
                need_dl = False

    if need_dl:
        b = _download_stream(
            dl_url,
            out_path,
            timeout=300,
            retries=4,
            expected_size=int(expected_size) if expected_size else None,
        )
    else:
        b = out_path.stat().st_size

    sha_fail = False
    if expected_sha and _sha256_file(out_path).lower() != expected_sha.lower():
        sha_fail = True

    if out_path.suffix.lower() == ".zip":
        extract_dir = raw_dir / f"extracted_{out_path.stem}"
        _safe_extract_zip(out_path, extract_dir)

    return (str(out_path), b, sha_fail)


def _acquire_mendeley_dataset(
    ref: str,
    raw_dir: Path,
    max_files: Optional[int] = None,
    max_workers: int = 6,
) -> Dict[str, Any]:
    """Query Mendeley Data public API for dataset files and download them concurrently with SHA-256 verification."""
    dataset_id, _, version = ref.partition(":")
    api_url = f"https://data.mendeley.com/public-api/datasets/{dataset_id}"
    try:
        sess = _get_session()
        resp = sess.get(api_url, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        files = payload.get("files") if isinstance(payload, dict) else payload
        if not isinstance(files, list) and version:
            resp_v = sess.get(f"{api_url}/files?version={version}", timeout=30)
            resp_v.raise_for_status()
            files = resp_v.json()
        if not isinstance(files, list):
            return {"status": "failed", "resolved_url": api_url, "error": "Unexpected Mendeley API response."}

        target_files = files[:max_files] if max_files is not None else files
        downloaded: List[str] = []
        total_bytes = 0
        checksum_failures = 0
        errors: List[str] = []

        workers = 1 if len(target_files) <= 2 else max(1, min(max_workers, len(target_files)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_download_mendeley_item, item, raw_dir) for item in target_files]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    path_str, b, sha_fail = fut.result()
                    if path_str:
                        downloaded.append(path_str)
                        total_bytes += b
                        if sha_fail:
                            checksum_failures += 1
                except Exception as exc:
                    errors.append(str(exc))

        return {
            "status": "downloaded" if downloaded and not errors else ("partial" if downloaded else "failed"),
            "resolved_url": api_url,
            "files_available_remote": len(files),
            "files_downloaded": len(downloaded),
            "checksum_failures": checksum_failures,
            "errors": errors[:10],
            "bytes_downloaded": total_bytes,
        }
    except Exception as exc:
        return {"status": "failed", "resolved_url": api_url, "error": str(exc)}


def _acquire_zenodo_dataset(ref: str, raw_dir: Path, max_workers: int = 4) -> Dict[str, Any]:
    """Download files from a Zenodo record API."""
    api_url = f"https://zenodo.org/api/records/{ref}"
    try:
        sess = _get_session()
        resp = sess.get(api_url, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        files = payload.get("files", [])
        if not files:
            return {"status": "unavailable", "resolved_url": api_url, "error": "No files listed in Zenodo record."}

        downloaded = []
        total_bytes = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(files))) as pool:
            futs = []
            for f in files:
                url = (f.get("links") or {}).get("self")
                name = f.get("key") or "zenodo_file.bin"
                size = f.get("size")
                if not url:
                    continue
                out_path = raw_dir / name
                if out_path.is_file() and (size is None or out_path.stat().st_size == int(size)):
                    downloaded.append(str(out_path))
                    total_bytes += out_path.stat().st_size
                else:
                    futs.append((out_path, pool.submit(_download_stream, url, out_path, 300, 3, size)))
            for out_path, fut in futs:
                b = fut.result()
                downloaded.append(str(out_path))
                total_bytes += b
                if out_path.suffix.lower() == ".zip":
                    _safe_extract_zip(out_path, raw_dir / f"extracted_{out_path.stem}")

        return {
            "status": "downloaded",
            "resolved_url": api_url,
            "files_downloaded": len(downloaded),
            "bytes_downloaded": total_bytes,
        }
    except Exception as exc:
        return {"status": "failed", "resolved_url": api_url, "error": str(exc)}


def _acquire_kaggle_dataset(ref: str, raw_dir: Path) -> Dict[str, Any]:
    """Download Kaggle dataset if KAGGLE_USERNAME, KAGGLE_KEY, and owner/slug are available."""
    if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        return {
            "status": "skipped_missing_credentials",
            "error": "Set KAGGLE_USERNAME and KAGGLE_KEY in .env to download Kaggle datasets.",
        }
    if "/" not in ref:
        return {
            "status": "manual_slug_required",
            "error": f"Specify full owner/dataset slug instead of '{ref}'.",
        }
    kaggle_bin = shutil.which("kaggle")
    if not kaggle_bin:
        return {"status": "skipped_missing_cli", "error": "Install `kaggle` CLI package to fetch Kaggle datasets."}
    try:
        subprocess.run(
            [kaggle_bin, "datasets", "download", "-d", ref, "-p", str(raw_dir), "--unzip"],
            check=True,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        return {"status": "downloaded", "resolved_url": f"https://www.kaggle.com/datasets/{ref}"}
    except Exception as exc:
        return {"status": "failed", "error": str(exc)}


def _inspect_single_file(p: Path) -> Tuple[int, str, Optional[Tuple[int, int]], bool]:
    size = p.stat().st_size
    ext = p.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        try:
            with Image.open(p) as im:
                return (size, "img", im.size, False)
        except Exception:
            return (size, "img", None, True)
    if ext in VIDEO_EXTENSIONS:
        return (size, "vid", None, False)
    if ext in ANNOTATION_EXTENSIONS:
        return (size, "ann", None, False)
    return (size, "other", None, False)


def _inspect_directory_stats(root: Path) -> Dict[str, Any]:
    """Scan downloaded directory for exact file counts, bytes, and resolution range."""
    files = [p for p in root.rglob("*") if p.is_file() and not p.name.endswith(".part")]
    total_bytes = 0
    image_count = 0
    video_count = 0
    annotation_count = 0
    widths: List[int] = []
    heights: List[int] = []
    corrupted = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for size, kind, dims, is_bad in pool.map(_inspect_single_file, files):
            total_bytes += size
            if kind == "img":
                image_count += 1
                if is_bad:
                    corrupted += 1
                elif dims:
                    widths.append(dims[0])
                    heights.append(dims[1])
            elif kind == "vid":
                video_count += 1
            elif kind == "ann":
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
    target_size_gb: float = 10.0,
    max_workers: int = 6,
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
                spec.download_ref,
                src_dir,
                max_files=mendeley_max_files,
                max_workers=max_workers,
            )
        elif spec.download_method == "zenodo_api":
            dl_result = _acquire_zenodo_dataset(spec.download_ref, src_dir, max_workers=max_workers)
        elif spec.download_method == "kaggle":
            dl_result = _acquire_kaggle_dataset(spec.download_ref, src_dir)
        else:
            dl_result = {"status": "unsupported_method", "error": spec.download_method}

        stats = _inspect_directory_stats(src_dir)
        has_media = (stats["image_count"] + stats["video_count"]) > 0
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
            "data_quality": "verified_clean" if stats["corrupted_images_detected"] == 0 and has_media else "check_required",
            "integrity_status": dl_result.get("status", "unknown"),
        }
        entries.append(entry)

    total_bytes = sum(e["dataset_size_bytes"] for e in entries)
    total_images = sum(e["image_count"] for e in entries)
    total_videos = sum(e["video_count"] for e in entries)
    target_bytes = int(target_size_gb * (1024**3))
    shortfall_bytes = max(0, target_bytes - total_bytes)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "storage_root": str(storage_root),
        "target_size_gb": target_size_gb,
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
    parser.add_argument("--target-gb", type=float, default=10.0)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    result = acquire_datasets(
        Path(args.storage_root),
        source_ids=args.sources,
        mendeley_max_files=args.mendeley_max_files,
        target_size_gb=args.target_gb,
        max_workers=args.workers,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
