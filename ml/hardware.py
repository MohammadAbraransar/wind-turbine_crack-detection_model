"""Runtime GPU/CPU hardware discovery and automatic training/inference tuning."""

from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass
from typing import Any, Dict

import psutil
import torch


@dataclass
class ComputeProfile:
    """Resolved compute configuration based on real detected hardware."""

    device_str: str
    backend: str  # cuda | mps | cpu
    device_name: str
    gpu_count: int
    vram_total_gb: float
    ram_total_gb: float
    cpu_count: int
    amp_enabled: bool
    amp_dtype: str
    recommended_batch_size: int
    recommended_num_workers: int
    cuda_version: str | None
    os_name: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def detect_compute_profile(
    requested_device: str = "auto",
    enable_amp: bool = True,
    batch_size_cfg: str = "auto",
    num_workers_cfg: str = "auto",
) -> ComputeProfile:
    """Inspect real hardware at runtime without hardcoding GPU IDs or capacities."""
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    cpu_count = os.cpu_count() or 1
    os_name = platform.platform()

    backend = "cpu"
    device_str = "cpu"
    device_name = platform.processor() or "CPU"
    gpu_count = 0
    vram_gb = 0.0
    cuda_version = None
    amp_ok = False
    amp_dtype = "float32"

    want = requested_device.lower()
    if want in ("auto", "cuda") and torch.cuda.is_available():
        backend = "cuda"
        device_str = "cuda:0"
        gpu_count = torch.cuda.device_count()
        props = torch.cuda.get_device_properties(0)
        device_name = props.name
        vram_gb = round(props.total_memory / (1024**3), 2)
        cuda_version = torch.version.cuda
        amp_ok = bool(enable_amp)
        amp_dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    elif want in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        backend = "mps"
        device_str = "mps"
        device_name = "Apple Silicon MPS"
        gpu_count = 1
        amp_ok = False

    if batch_size_cfg != "auto":
        rec_batch = max(1, int(batch_size_cfg))
    else:
        if backend == "cuda":
            if vram_gb >= 20:
                rec_batch = 16
            elif vram_gb >= 10:
                rec_batch = 8
            elif vram_gb >= 6:
                rec_batch = 4
            else:
                rec_batch = 2
        else:
            rec_batch = 1 if ram_gb < 6.0 else 2

    if num_workers_cfg != "auto":
        rec_workers = max(0, int(num_workers_cfg))
    else:
        if platform.system() == "Windows" and ram_gb < 8.0:
            rec_workers = 0
        else:
            rec_workers = min(4, max(0, cpu_count // 2))

    return ComputeProfile(
        device_str=device_str,
        backend=backend,
        device_name=device_name,
        gpu_count=gpu_count,
        vram_total_gb=vram_gb,
        ram_total_gb=ram_gb,
        cpu_count=cpu_count,
        amp_enabled=amp_ok,
        amp_dtype=amp_dtype,
        recommended_batch_size=rec_batch,
        recommended_num_workers=rec_workers,
        cuda_version=cuda_version,
        os_name=os_name,
    )
