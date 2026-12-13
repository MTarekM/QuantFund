"""Causal technical features for OHLCV research.

All indicators use current and past bars only. Callers remain responsible for
using exchange-session-aware data and handling warm-up NaNs.
"""
import pandas as pd


REQUIRED = {"Open", "High", "Low", "Close", "Volume"}


def validate_ohlcv(frame: pd.DataFrame) -> None:
    missing = REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("OHLCV frame is empty")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("Timestamps must be sorted ascending")
    if frame.index.has_duplicates:
        raise ValueError("Duplicate bar timestamps detected")
    if (frame["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative")
    invalid = (
        (frame["High"] < frame[["Open", "Close", "Low"]].max(axis=1))
        | (frame["Low"] > frame[["Open", "Close", "High"]].min(axis=1))
        | (frame[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
    )
    if invalid.any():
        raise ValueError("Invalid OHLC price relationships")


def add_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with EMA, VWAP, MACD, Bollinger, RSI, Williams %R and ATR."""
    validate_ohlcv(frame)
    out = frame.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    volume = out["Volume"].astype(float)

    for period in (20, 50, 100):
        out[f"EMA_{period}"] = close.ewm(span=period, adjust=False, min_periods=period).mean()

    typical = (high + low + close) / 3
    pv = typical * volume
    if isinstance(out.index, pd.DatetimeIndex):
        session = pd.Series(out.index.date, index=out.index)
        cumulative_pv = pv.groupby(session).cumsum()
        cumulative_volume = volume.groupby(session).cumsum()
    else:
        cumulative_pv = pv.cumsum()
        cumulative_volume = volume.cumsum()
    out["VWAP"] = cumulative_pv.div(cumulative_volume.where(cumulative_volume > 0))

    fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
    slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
    out["MACD"] = fast - slow
    out["MACD_SIGNAL"] = out["MACD"].ewm(span=9, adjust=False, min_periods=9).mean()
    out["MACD_HIST"] = out["MACD"] - out["MACD_SIGNAL"]

    mid = close.rolling(20, min_periods=20).mean()
    std = close.rolling(20, min_periods=20).std(ddof=0)
    out["BB_MID"] = mid
    out["BB_UPPER"] = mid + 2 * std
    out["BB_LOWER"] = mid - 2 * std

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain.div(avg_loss.where(avg_loss > 0))
    out["RSI_14"] = 100 - (100 / (1 + rs))
    out.loc[(avg_loss == 0) & (avg_gain > 0), "RSI_14"] = 100
    out.loc[(avg_loss == 0) & (avg_gain == 0), "RSI_14"] = 50

    highest = high.rolling(14, min_periods=14).max()
    lowest = low.rolling(14, min_periods=14).min()
    spread = (highest - lowest).where((highest - lowest) > 0)
    out["WILLIAMS_R_14"] = -100 * (highest - close) / spread

    previous_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    out["ATR_14"] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    return out
