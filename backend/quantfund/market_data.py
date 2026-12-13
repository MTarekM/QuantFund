"""Market-data ingestion contracts and conservative quality checks.

No exchange feed is bundled. User-supplied bars remain unverified regardless of
whether their OHLCV structure passes validation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Protocol

import pandas as pd

from .indicators import REQUIRED, validate_ohlcv
from .models import Market, Timeframe


def parse_timestamps_utc(values) -> pd.DatetimeIndex:
    """Parse timestamps only when each value carries an explicit timezone offset."""
    parsed = []
    for value in values:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp) or timestamp.tzinfo is None:
            raise ValueError(
                "Every bar timestamp must include an explicit timezone offset (for example Z or +02:00)"
            )
        parsed.append(timestamp.tz_convert("UTC"))
    return pd.DatetimeIndex(parsed, name="timestamp")


@dataclass(frozen=True)
class DataManifest:
    market: Market
    symbol: str
    timeframe: Timeframe
    provider: str
    source_type: str
    currency: str
    timezone_name: str
    adjusted_for_corporate_actions: bool
    licence_status: str
    retrieved_at: str
    provenance_verified: bool = False
    source_timezone_name: str = "explicit_offsets"


class MarketDataAdapter(Protocol):
    """Provider contract. Concrete adapters must document licensing and adjustments."""

    name: str

    def fetch(self, market: Market, symbol: str, timeframe: Timeframe,
              start: datetime, end: datetime) -> tuple[pd.DataFrame, DataManifest]:
        ...


class SuppliedBarsAdapter:
    """Wrap caller-supplied bars without claiming they came from a verified provider."""

    name = "user_supplied"

    def fetch(self, market: Market, symbol: str, timeframe: Timeframe,
              start: datetime | None = None,
              end: datetime | None = None) -> tuple[pd.DataFrame, DataManifest]:
        raise NotImplementedError(
            "SuppliedBarsAdapter accepts a DataFrame via load(); it does not fetch remote data."
        )

    def load(self, rows: list[dict], market: Market, symbol: str,
             timeframe: Timeframe, source_timezone_name: str = "explicit_offsets") -> tuple[pd.DataFrame, DataManifest]:
        if not rows:
            raise ValueError("At least one OHLCV bar is required")
        frame = pd.DataFrame(rows)
        if "timestamp" not in frame.columns:
            raise ValueError("Bars must include timestamp")
        frame.index = parse_timestamps_utc(frame.pop("timestamp"))
        frame.index.name = "timestamp"
        manifest = DataManifest(
            market=market,
            symbol=symbol.strip().upper(),
            timeframe=timeframe,
            provider=self.name,
            source_type="user_supplied",
            currency="unspecified",
            timezone_name="UTC",
            adjusted_for_corporate_actions=False,
            licence_status="not_asserted",
            retrieved_at=datetime.now(timezone.utc).isoformat(),
            provenance_verified=False,
            source_timezone_name=source_timezone_name,
        )
        return frame, manifest


def assess_market_data(frame: pd.DataFrame, manifest: DataManifest) -> dict:
    """Check structural integrity while keeping provenance as an independent gate."""
    issues: list[str] = []
    warnings: list[str] = []
    try:
        validate_ohlcv(frame)
    except (ValueError, TypeError) as exc:
        issues.append(str(exc))

    if not frame.empty:
        numeric_columns = sorted(REQUIRED)
        for column in numeric_columns:
            if column not in frame.columns:
                continue
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.isna().any():
                issues.append(f"{column} contains missing or non-numeric values")
            if not values.map(lambda value: pd.notna(value) and abs(float(value)) != float("inf")).all():
                issues.append(f"{column} contains non-finite values")
        if not isinstance(frame.index, pd.DatetimeIndex):
            issues.append("Index must be a DatetimeIndex")
        elif frame.index.tz is None:
            issues.append("Timestamps must be timezone-aware")
        if len(frame) < 100:
            warnings.append("Fewer than 100 bars: long-lookback indicators may be unavailable")

    if manifest.provider == "user_supplied" or not manifest.provenance_verified:
        warnings.append("Source provenance has not been independently verified")
    if manifest.licence_status != "verified":
        warnings.append("Market-data licence status is not verified")
    if not manifest.adjusted_for_corporate_actions:
        warnings.append("Corporate-action adjustment status is not confirmed")

    structure_valid = not issues
    provenance_valid = (
        manifest.provenance_verified
        and manifest.licence_status == "verified"
        and manifest.provider != "user_supplied"
    )
    return {
        "structure_status": "valid" if structure_valid else "invalid",
        "provenance_status": "verified" if provenance_valid else "unverified",
        "data_status": "validated" if structure_valid and provenance_valid else "unverified",
        "bar_count": len(frame),
        "first_timestamp": frame.index[0].isoformat() if len(frame) else None,
        "last_timestamp": frame.index[-1].isoformat() if len(frame) else None,
        "manifest": asdict(manifest),
        "issues": sorted(set(issues)),
        "warnings": sorted(set(warnings)),
        "eligible_for_paper_orders": structure_valid and provenance_valid,
    }
