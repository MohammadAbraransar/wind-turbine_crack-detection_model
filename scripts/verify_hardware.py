"""Phase 1 & Phase 4 Hardware, Storage, and Network Verification Probe."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import psutil
import requests


def inspect_hardware(storage_root: str | None = None, rover_url: str | None = None) -> Dict[str, Any]:
    """Collect real, non-fabricated hardware, storage, and network diagnostics."""
    report: Dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "ram_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
        "gpu": {"available": False, "backend": "none", "devices": []},
        "storage": None,
        "rover_connectivity": None,
    }

    # PyTorch / CUDA / MPS detection
    try:
        import torch

        report["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            devices = []
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                devices.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "vram_total_gb": round(props.total_memory / (1024**3), 2),
                        "compute_capability": f"{props.major}.{props.minor}",
                    }
                )
            report["gpu"] = {
                "available": True,
                "backend": "cuda",
                "cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "devices": devices,
            }
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            report["gpu"] = {"available": True, "backend": "mps", "devices": [{"name": "Apple MPS"}]}
    except ImportError as exc:
        report["torch_error"] = str(exc)

    # Storage probe
    target_path = storage_root or os.environ.get("STORAGE_ROOT")
    if target_path:
        p = Path(target_path)
        anchor = Path(p.anchor) if p.anchor else p
        if anchor.exists():
            check_p = p if p.exists() else anchor
            usage = shutil.disk_usage(check_p)
            report["storage"] = {
                "path": str(p),
                "mounted": True,
                "total_gb": round(usage.total / (1024**3), 2),
                "free_gb": round(usage.free / (1024**3), 2),
            }
        else:
            report["storage"] = {"path": str(p), "mounted": False}

    # Optional Rover probe
    r_url = rover_url or os.environ.get("ROVER_BASE_URL")
    if r_url and "<" not in r_url:
        try:
            resp = requests.get(f"{r_url.rstrip('/')}/health", timeout=2.0)
            report["rover_connectivity"] = {
                "url": r_url,
                "reachable": True,
                "status_code": resp.status_code,
            }
        except requests.RequestException as exc:
            report["rover_connectivity"] = {
                "url": r_url,
                "reachable": False,
                "error": str(exc),
            }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect hardware, storage, and rover connectivity.")
    parser.add_argument("--storage-root", default=None, help="Path to external SSD storage root.")
    parser.add_argument("--rover-url", default=None, help="Rover base URL to test connectivity.")
    args = parser.parse_args()
    print(json.dumps(inspect_hardware(args.storage_root, args.rover_url), indent=2))


if __name__ == "__main__":
    main()
