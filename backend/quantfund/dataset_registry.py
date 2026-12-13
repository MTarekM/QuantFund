"""Persistable market-data dataset records with explicit unverified provenance."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd

from .experiment_registry import dataset_fingerprint
from .market_data import DataManifest


def build_dataset_record(frame: pd.DataFrame, manifest: DataManifest) -> dict:
    """Build a stable OHLCV dataset record; provider labels never imply verification."""
    fingerprint = dataset_fingerprint(frame)
    bars = []
    for timestamp, row in frame.iterrows():
        bars.append({
            "timestamp": pd.Timestamp(timestamp).isoformat(),
            "Open": float(row["Open"]),
            "High": float(row["High"]),
            "Low": float(row["Low"]),
            "Close": float(row["Close"]),
            "Volume": float(row["Volume"]),
        })
    manifest_payload = asdict(manifest)
    manifest_payload["market"] = manifest.market.value
    manifest_payload["timeframe"] = manifest.timeframe.value
    return {
        "id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "market": manifest.market.value,
        "symbol": manifest.symbol,
        "timeframe": manifest.timeframe.value,
        "provider_label": manifest.provider,
        "dataset_sha256": fingerprint,
        "row_count": len(bars),
        "first_timestamp": bars[0]["timestamp"],
        "last_timestamp": bars[-1]["timestamp"],
        "manifest": manifest_payload,
        "provenance_status": "unverified_user_supplied",
        "execution_authority": "none",
        "bars": bars,
    }
