"""Immutable experiment metadata and deterministic dataset fingerprints."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd

from .config import settings


def dataset_fingerprint(frame: pd.DataFrame) -> str:
    """Hash ordered timestamps and OHLCV values using a stable JSON representation."""
    if frame.empty:
        raise ValueError("Cannot register an empty dataset")
    if frame.index.has_duplicates:
        raise ValueError("Dataset timestamps must be unique")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("Dataset timestamps must be in ascending chronological order")
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing OHLCV columns: {sorted(missing)}")
    canonical = frame.loc[:, ["Open", "High", "Low", "Close", "Volume"]].copy()
    index = pd.DatetimeIndex(frame.index)
    if index.tz is None:
        raise ValueError("Dataset timestamps must be timezone-aware; naive timestamps are ambiguous")
    canonical.index = index.tz_convert("UTC")
    payload = canonical.reset_index(names="timestamp").to_json(
        orient="records", date_format="iso", double_precision=15
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_experiment_record(
    *,
    frame: pd.DataFrame,
    result: dict,
    market: str,
    symbol: str,
    timeframe: str,
    strategy: str,
    strategy_version: str,
    parameters: dict,
    dataset_id: str | None = None,
    provider: str | None = None,
) -> dict:
    """Build a reproducible record; caller-supplied provider labels remain unverified."""
    if not symbol.strip():
        raise ValueError("symbol is required")
    if not strategy.strip() or not strategy_version.strip():
        raise ValueError("strategy and strategy_version are required")
    fingerprint = dataset_fingerprint(frame)
    canonical_parameters = json.loads(json.dumps(parameters, sort_keys=True, allow_nan=False))
    return {
        "id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "market": market,
        "symbol": symbol.strip().upper(),
        "timeframe": timeframe,
        "strategy": strategy.strip(),
        "strategy_version": strategy_version.strip(),
        "parameters": canonical_parameters,
        "dataset_id": dataset_id,
        "dataset_sha256": fingerprint,
        "provider_label": provider,
        "provenance_status": "unverified_user_supplied",
        "code_version": settings.code_version or "unknown",
        "metrics": {key: value for key, value in result.items() if key != "trades"},
        "trade_count": result.get("trade_count", 0),
        "trades": result.get("trades", []),
        "result": result,
        "execution_authority": "none",
        "mode": "backtest_only",
    }
