"""External 512 GB SSD storage manager, health monitor, and backup utilities."""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional


STORAGE_SUBDIRS = (
    "datasets/raw",
    "datasets/processed",
    "datasets/annotated",
    "datasets/splits/train",
    "datasets/splits/val",
    "datasets/splits/test",
    "datasets/augmented",
    "checkpoints",
    "models",
    "exports",
    "inspections/images",
    "inspections/annotated",
    "inspections/videos",
    "reports",
    "logs",
    "backups",
    "db",
    "rag_index",
    "knowledge_base",
)


@dataclass
class StorageHealth:
    """Snapshot of external SSD availability and capacity."""

    root: str
    mounted: bool
    writable: bool
    total_bytes: int
    used_bytes: int
    free_bytes: int
    free_gb: float
    used_percent: float
    status: str  # OK | WARNING | CRITICAL | DISCONNECTED
    checked_at: str
    error: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


class StorageDisconnectedError(OSError):
    """Raised when the external SSD root is unavailable or disconnected."""


class StorageLowSpaceError(OSError):
    """Raised when free space falls below the critical minimum threshold."""


class StorageManager:
    """Manages directory hierarchy, health monitoring, and backups on the 512 GB SSD."""

    def __init__(
        self,
        root: Path,
        warn_free_gb: float = 10.0,
        min_free_gb: float = 2.0,
    ) -> None:
        self.root = Path(root)
        self.warn_free_gb = warn_free_gb
        self.min_free_gb = min_free_gb

    def ensure_layout(self) -> Dict[str, Path]:
        """Verify SSD is reachable and create standard non-destructive directories."""
        health = self.check_health(require_writable=True)
        if not health.mounted:
            raise StorageDisconnectedError(
                f"Storage root '{self.root}' is disconnected or inaccessible: {health.error}"
            )
        paths: Dict[str, Path] = {}
        for rel in STORAGE_SUBDIRS:
            target = self.root / rel
            target.mkdir(parents=True, exist_ok=True)
            paths[rel] = target
        return paths

    def path_for(self, key: str) -> Path:
        """Return resolved subdirectory path inside STORAGE_ROOT."""
        return self.root / key

    def check_health(self, require_writable: bool = False) -> StorageHealth:
        """Inspect mount status, writability, and disk usage safely."""
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            # On Windows, check if drive anchor exists first to detect disconnected USB SSD
            anchor = Path(self.root.anchor) if self.root.anchor else self.root
            if not anchor.exists():
                return StorageHealth(
                    root=str(self.root),
                    mounted=False,
                    writable=False,
                    total_bytes=0,
                    used_bytes=0,
                    free_bytes=0,
                    free_gb=0.0,
                    used_percent=0.0,
                    status="DISCONNECTED",
                    checked_at=now_iso,
                    error=f"Drive/mount anchor '{anchor}' does not exist.",
                )

            self.root.mkdir(parents=True, exist_ok=True)
            usage = shutil.disk_usage(self.root)
            writable = os.access(self.root, os.W_OK)
            if require_writable and writable:
                probe = self.root / ".ssd_write_probe"
                probe.write_text(now_iso, encoding="utf-8")
                probe.unlink(missing_ok=True)

            free_gb = usage.free / (1024**3)
            used_pct = (usage.used / usage.total * 100.0) if usage.total > 0 else 0.0
            if not writable:
                status = "CRITICAL"
            elif free_gb < self.min_free_gb:
                status = "CRITICAL"
            elif free_gb < self.warn_free_gb:
                status = "WARNING"
            else:
                status = "OK"

            return StorageHealth(
                root=str(self.root),
                mounted=True,
                writable=writable,
                total_bytes=usage.total,
                used_bytes=usage.used,
                free_bytes=usage.free,
                free_gb=round(free_gb, 3),
                used_percent=round(used_pct, 2),
                status=status,
                checked_at=now_iso,
            )
        except OSError as exc:
            return StorageHealth(
                root=str(self.root),
                mounted=False,
                writable=False,
                total_bytes=0,
                used_bytes=0,
                free_bytes=0,
                free_gb=0.0,
                used_percent=0.0,
                status="DISCONNECTED",
                checked_at=now_iso,
                error=str(exc),
            )

    def assert_ready_for_write(self) -> StorageHealth:
        """Fail safely if SSD is disconnected or below minimum free space."""
        health = self.check_health(require_writable=True)
        if not health.mounted or not health.writable:
            raise StorageDisconnectedError(
                f"External storage unavailable at '{self.root}': {health.error}"
            )
        if health.free_gb < self.min_free_gb:
            raise StorageLowSpaceError(
                f"Insufficient storage at '{self.root}': {health.free_gb:.2f} GB free < "
                f"{self.min_free_gb:.2f} GB minimum."
            )
        return health

    def create_backup(self, source_paths: list[Path], label: str = "manual") -> Path:
        """Create a timestamped backup archive of critical DB/manifests/configs (never deletes raw data)."""
        self.assert_ready_for_write()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_dir = self.path_for("backups") / f"backup_{label}_{stamp}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        copied = []
        for src in source_paths:
            src = Path(src)
            if not src.exists():
                continue
            dst = backup_dir / src.name
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
            copied.append(str(src))

        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "label": label,
            "items": copied,
        }
        (backup_dir / "backup_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return backup_dir
