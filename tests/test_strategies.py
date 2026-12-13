import pandas as pd

from quantfund.strategies import analyze_swing_setup


def make_bars(periods=150, freq="15min"):
    idx = pd.date_range("2025-01-01", periods=periods, freq=freq, tz="UTC")
    close = pd.Series(range(100, 100 + periods), index=idx, dtype=float)
    return pd.DataFrame({
        "Open": close - 0.1,
        "High": close + 1,
        "Low": close - 1,
        "Close": close,
        "Volume": 1000.0,
    }, index=idx)


def test_swing_setup_is_candidate_not_order():
    result = analyze_swing_setup({
        "15m": make_bars(),
        "4h": make_bars(freq="4h"),
        "1d": make_bars(freq="1D"),
    })
    assert result["status"] == "candidate_for_research"
    assert result["candidate"] == "long_candidate"
    assert "warning" in result
    assert "paper_order" not in result


def test_swing_setup_requires_all_timeframes():
    result = analyze_swing_setup({"15m": make_bars()})
    assert result["status"] == "insufficient_data"
    assert set(result["missing_timeframes"]) == {"4h", "1d"}


def test_swing_setup_rejects_short_history():
    short = make_bars(30)
    result = analyze_swing_setup({"15m": short, "4h": short, "1d": short})
    assert result["status"] == "insufficient_history"
