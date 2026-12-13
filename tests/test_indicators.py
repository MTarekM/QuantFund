import pandas as pd
import pytest

from quantfund.indicators import add_indicators, validate_ohlcv


def bars(n=150):
    idx = pd.date_range("2025-01-01 09:30", periods=n, freq="15min", tz="UTC")
    close = pd.Series(range(100, 100 + n), index=idx, dtype=float)
    return pd.DataFrame({
        "Open": close - 0.2,
        "High": close + 1,
        "Low": close - 1,
        "Close": close,
        "Volume": 1000.0,
    }, index=idx)


def test_indicator_columns_and_causal_values():
    result = add_indicators(bars())
    for column in ["EMA_20", "EMA_50", "EMA_100", "VWAP", "MACD",
                   "MACD_SIGNAL", "BB_UPPER", "BB_LOWER", "RSI_14",
                   "WILLIAMS_R_14", "ATR_14"]:
        assert column in result
    assert result["EMA_20"].iloc[-1] < result["Close"].iloc[-1]
    assert result["RSI_14"].dropna().between(0, 100).all()
    assert result["WILLIAMS_R_14"].dropna().between(-100, 0).all()


def test_rejects_duplicate_timestamps():
    frame = bars()
    frame.index = [*frame.index[:-1], frame.index[-2]]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_ohlcv(frame)


def test_rejects_negative_volume():
    frame = bars()
    frame.iloc[10, frame.columns.get_loc("Volume")] = -1
    with pytest.raises(ValueError, match="Volume"):
        validate_ohlcv(frame)


def test_vwap_resets_each_session():
    frame = bars(4)
    second = frame.copy()
    second.index = second.index + pd.Timedelta(days=1)
    both = pd.concat([frame, second])
    result = add_indicators(both)
    assert result["VWAP"].iloc[0] == pytest.approx(result["VWAP"].iloc[4])
