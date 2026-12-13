import pandas as pd

from quantfund.market_data import SuppliedBarsAdapter, assess_market_data
from quantfund.models import Market, Timeframe


def supplied_frame():
    idx = pd.date_range("2025-01-01", periods=120, freq="4h", tz="UTC")
    close = pd.Series(range(100, 220), index=idx, dtype=float)
    return pd.DataFrame({
        "Open": close - 0.2, "High": close + 1, "Low": close - 1,
        "Close": close, "Volume": 1000.0,
    }, index=idx)


def test_structurally_valid_user_bars_remain_unverified():
    rows = supplied_frame().reset_index(names="timestamp").to_dict("records")
    frame, manifest = SuppliedBarsAdapter().load(rows, Market.US, "AAPL", Timeframe.H4)
    result = assess_market_data(frame, manifest)
    assert result["structure_status"] == "valid"
    assert result["provenance_status"] == "unverified"
    assert result["data_status"] == "unverified"
    assert not result["eligible_for_paper_orders"]


def test_bad_ohlcv_is_not_structurally_valid():
    frame = supplied_frame()
    frame.iloc[0, frame.columns.get_loc("High")] = 1
    rows = frame.reset_index(names="timestamp").to_dict("records")
    loaded, manifest = SuppliedBarsAdapter().load(rows, Market.US, "AAPL", Timeframe.H4)
    result = assess_market_data(loaded, manifest)
    assert result["structure_status"] == "invalid"
    assert result["data_status"] == "unverified"
    assert result["issues"]


def test_missing_timestamp_is_rejected():
    adapter = SuppliedBarsAdapter()
    try:
        adapter.load([{"Open": 1}], Market.EGX, "COMI", Timeframe.D1)
    except ValueError as exc:
        assert "timestamp" in str(exc)
    else:
        raise AssertionError("Missing timestamp must be rejected")

def test_missing_ohlcv_column_returns_quality_failure_not_server_error():
    rows = supplied_frame().reset_index(names="timestamp").drop(columns=["Volume"]).to_dict("records")
    loaded, manifest = SuppliedBarsAdapter().load(rows, Market.US, "AAPL", Timeframe.H4)
    result = assess_market_data(loaded, manifest)
    assert result["structure_status"] == "invalid"
    assert any("Volume" in issue for issue in result["issues"])


def test_naive_market_data_timestamps_are_rejected():
    rows = supplied_frame().reset_index(names="timestamp").to_dict("records")
    rows[0]["timestamp"] = "2025-01-01T00:00:00"
    try:
        SuppliedBarsAdapter().load(rows, Market.US, "AAPL", Timeframe.H4)
    except ValueError as exc:
        assert "explicit timezone offset" in str(exc)
    else:
        raise AssertionError("Naive timestamps must not be silently interpreted as UTC")


def test_explicit_non_utc_offsets_are_normalized_to_utc():
    from quantfund.market_data import parse_timestamps_utc

    index = parse_timestamps_utc(["2025-01-01T10:00:00+02:00"])
    assert index[0].isoformat() == "2025-01-01T08:00:00+00:00"
