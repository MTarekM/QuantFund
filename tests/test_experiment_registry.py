import pandas as pd
import pytest

from quantfund.experiment_registry import build_experiment_record, dataset_fingerprint
from quantfund.storage import SQLiteStore
from quantfund.config import settings


def sample_frame():
    index = pd.date_range("2025-01-01", periods=4, freq="4h", tz="UTC")
    return pd.DataFrame({
        "Open": [100, 101, 102, 103],
        "High": [102, 103, 104, 105],
        "Low": [99, 100, 101, 102],
        "Close": [101, 102, 103, 104],
        "Volume": [1000, 1100, 1200, 1300],
        "signal": [0, 1, 0, -1],
    }, index=index)


def sample_experiment(frame=None):
    frame = frame if frame is not None else sample_frame()
    return build_experiment_record(
        frame=frame,
        result={
            "mode": "backtest_only",
            "trade_count": 1,
            "final_equity": 100250.0,
            "trades": [{"net_pnl": 250.0}],
        },
        market="US",
        symbol="AAPL",
        timeframe="4h",
        strategy="ema_momentum",
        strategy_version="1.0.0",
        parameters={"risk_fraction": 0.005, "fee_bps": 5},
        provider="user_upload",
    )


def test_dataset_fingerprint_is_stable_and_sensitive_to_bar_changes():
    frame = sample_frame()
    assert dataset_fingerprint(frame) == dataset_fingerprint(frame.copy())
    changed = frame.astype(float).copy()
    changed.loc[changed.index[-1], "Close"] += 0.01
    assert dataset_fingerprint(frame) != dataset_fingerprint(changed)


def test_dataset_fingerprint_rejects_duplicate_or_unsorted_timestamps():
    frame = sample_frame()
    duplicate = pd.concat([frame, frame.iloc[[-1]]])
    with pytest.raises(ValueError, match="unique"):
        dataset_fingerprint(duplicate)
    with pytest.raises(ValueError, match="ascending"):
        dataset_fingerprint(frame.iloc[::-1])


def test_experiment_record_marks_user_data_unverified_and_has_no_authority():
    record = sample_experiment()
    assert len(record["dataset_sha256"]) == 64
    assert record["provenance_status"] == "unverified_user_supplied"
    assert record["provider_label"] == "user_upload"
    assert record["execution_authority"] == "none"
    assert record["strategy_version"] == "1.0.0"
    assert "trades" not in record["metrics"]


def test_experiments_persist_and_can_be_retrieved_after_restart(tmp_path):
    url = f"sqlite:///{tmp_path / 'experiments.db'}"
    first = SQLiteStore(url)
    record = sample_experiment()
    first.save_experiment(record)

    second = SQLiteStore(url)
    restored = second.get_experiment(record["id"])
    assert restored == record
    assert second.list_experiments() == [record]


def test_experiment_list_limit_is_bounded():
    store = SQLiteStore("sqlite:///:memory:")
    with pytest.raises(ValueError, match="limit"):
        store.list_experiments(0)
    with pytest.raises(ValueError, match="limit"):
        store.list_experiments(501)


def test_dataset_fingerprint_rejects_naive_timestamps():
    frame = sample_frame()
    frame.index = frame.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        dataset_fingerprint(frame)


def test_empty_code_version_environment_is_recorded_as_unknown(monkeypatch):
    monkeypatch.setattr(settings, "code_version", "")
    record = sample_experiment()
    assert record["code_version"] == "unknown"
