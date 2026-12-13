"""Consistent, integrity-checked SQLite backup utility."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from uuid import uuid4

from .config import settings
from .storage import sqlite_path


def backup_sqlite(database_url: str, destination: str | Path) -> dict:
    """Create an atomic SQLite snapshot using SQLite's online backup API."""
    source = sqlite_path(database_url)
    if source == ":memory:":
        raise ValueError("In-memory databases cannot be backed up by this utility")
    source_path = Path(source).resolve()
    if not source_path.is_file():
        raise FileNotFoundError("Source SQLite database does not exist")
    destination_path = Path(destination).resolve()
    if destination_path == source_path:
        raise ValueError("Backup destination must differ from the source database")
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination_path.with_name(
        f".{destination_path.name}.{uuid4().hex}.tmp"
    )

    source_connection = sqlite3.connect(str(source_path), timeout=30)
    backup_connection = sqlite3.connect(str(temporary_path), timeout=30)
    try:
        source_connection.backup(backup_connection)
        integrity = backup_connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"Backup integrity check failed: {integrity}")
        backup_connection.commit()
    except Exception:
        backup_connection.close()
        source_connection.close()
        temporary_path.unlink(missing_ok=True)
        raise
    else:
        backup_connection.close()
        source_connection.close()

    os.replace(temporary_path, destination_path)
    hasher = hashlib.sha256()
    with destination_path.open("rb") as backup_file:
        for chunk in iter(lambda: backup_file.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    return {
        "destination": str(destination_path),
        "size_bytes": destination_path.stat().st_size,
        "sha256": digest,
        "integrity_check": "ok",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a consistent QuantFund SQLite backup")
    parser.add_argument("--destination", required=True, help="Destination backup file path")
    args = parser.parse_args()
    print(json.dumps(backup_sqlite(settings.database_url, args.destination), indent=2))


if __name__ == "__main__":
    main()
