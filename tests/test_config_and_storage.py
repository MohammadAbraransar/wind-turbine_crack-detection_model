"""Tests for zero-hardcoding configuration validation and 512 GB SSD storage management."""

from __future__ import annotations

from pathlib import Path
import pytest

from config.settings import ConfigurationError, load_settings
from storage.manager import StorageDisconnectedError, StorageManager


def test_missing_required_config_raises_clear_error(monkeypatch, tmp_path):
    monkeypatch.setenv("WTI_ENV_FILE", str(tmp_path / "nonexistent.env"))
    for key in ("STORAGE_ROOT", "DATABASE_URL", "JWT_SECRET_KEY"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ConfigurationError) as exc_info:
        load_settings(strict=True)
    assert "STORAGE_ROOT" in str(exc_info.value)


def test_storage_manager_layout_health_and_backup(tmp_path):
    ssd_root = tmp_path / "ssd512"
    mgr = StorageManager(root=ssd_root, warn_free_gb=0.01, min_free_gb=0.001)
    paths = mgr.ensure_layout()
    assert "datasets/raw" in paths
    assert (ssd_root / "models").is_dir()

    health = mgr.check_health(require_writable=True)
    assert health.mounted is True
    assert health.writable is True
    assert health.status in ("OK", "WARNING")

    sample_file = ssd_root / "datasets" / "manifest.json"
    sample_file.write_text('{"test": true}', encoding="utf-8")
    backup_dir = mgr.create_backup([sample_file], label="unit")
    assert (backup_dir / "manifest.json").is_file()
    assert (backup_dir / "backup_manifest.json").is_file()


def test_storage_manager_handles_disconnected_drive(tmp_path):
    mgr = StorageManager(root=Path("Z:/nonexistent_ssd_mount/project"))
    health = mgr.check_health()
    if not Path("Z:/").exists():
        assert health.mounted is False
        assert health.status == "DISCONNECTED"
        with pytest.raises(StorageDisconnectedError):
            mgr.assert_ready_for_write()
