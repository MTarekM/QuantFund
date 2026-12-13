import pytest

from quantfund.backup import backup_sqlite
from quantfund.storage import SQLiteStore


def test_sqlite_backup_is_integrity_checked_and_restorable(tmp_path):
    source = tmp_path / "source.db"
    destination = tmp_path / "backups" / "quantfund.db"
    store = SQLiteStore(f"sqlite:///{source}")
    dataset = {
        "id": "dataset-backup",
        "created_at": "2026-12-13T00:00:00+00:00",
        "market": "EGX",
        "symbol": "COMI",
        "timeframe": "1d",
        "dataset_sha256": "d" * 64,
        "bars": [{"timestamp": "2026-01-01T00:00:00+00:00"}],
    }
    store.save_dataset(dataset)
    report = backup_sqlite(f"sqlite:///{source}", destination)
    assert report["integrity_check"] == "ok"
    assert report["size_bytes"] > 0
    assert len(report["sha256"]) == 64
    restored = SQLiteStore(f"sqlite:///{destination}")
    assert restored.get_dataset("dataset-backup") == dataset


def test_sqlite_backup_rejects_memory_database():
    with pytest.raises(ValueError, match="In-memory"):
        backup_sqlite("sqlite:///:memory:", "/tmp/unused-backup.db")


def test_sqlite_backup_rejects_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        backup_sqlite(f"sqlite:///{tmp_path / 'missing.db'}", tmp_path / "backup.db")


def test_sqlite_backup_rejects_same_source_and_destination(tmp_path):
    source = tmp_path / "same.db"
    SQLiteStore(f"sqlite:///{source}")
    with pytest.raises(ValueError, match="differ"):
        backup_sqlite(f"sqlite:///{source}", source)
