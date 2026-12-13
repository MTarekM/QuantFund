import numpy as np
import pandas as pd
import pytest

from quantfund.walk_forward import walk_forward_backtest


def sample_bars(count=10):
    index = pd.date_range("2025-01-01", periods=count, freq="4h", tz="UTC")
    close = [100 + i * 0.1 for i in range(count)]
    return pd.DataFrame({
        "Open": close,
        "High": [value + 0.3 for value in close],
        "Low": [value - 0.3 for value in close],
        "Close": close,
        "Volume": [1000] * count,
    }, index=index)


def test_walk_forward_uses_ordered_expanding_windows_and_only_past_bars():
    frame = sample_bars()
    seen_ends = []

    def causal_signal(history):
        seen_ends.append(history.index[-1])
        assert history.index[-1] <= frame.index[-1]
        return 1

    result = walk_forward_backtest(
        frame, causal_signal, train_size=4, test_size=3, step_size=3,
        backtest_parameters={"fee_bps": 0, "slippage_bps": 0},
    )
    assert result["fold_count"] == 2
    assert result["total_test_bars"] == 6
    assert result["folds"][0]["train_end"] == frame.index[3].isoformat()
    assert result["folds"][0]["test_start"] == frame.index[4].isoformat()
    assert result["folds"][1]["test_start"] == frame.index[7].isoformat()
    assert result["fold_accounting"].startswith("independent")
    assert seen_ends == sorted(seen_ends)


def test_first_out_of_sample_entry_uses_last_training_close_signal():
    frame = sample_bars()

    result = walk_forward_backtest(
        frame, lambda history: 1, train_size=4, test_size=2,
        backtest_parameters={"fee_bps": 0, "slippage_bps": 0},
    )
    first_fold = result["folds"][0]["result"]
    assert first_fold["trade_count"] >= 1
    assert first_fold["trades"][0]["entry_time"] == frame.index[4].isoformat()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"train_size": 1, "test_size": 2},
        {"train_size": 4, "test_size": 0},
        {"train_size": 4, "test_size": 2, "step_size": 0},
    ],
)
def test_walk_forward_rejects_invalid_window_sizes(kwargs):
    with pytest.raises(ValueError):
        walk_forward_backtest(sample_bars(), lambda history: 0, **kwargs)


def test_walk_forward_rejects_signal_leakage_contract_violations():
    with pytest.raises(ValueError, match="integer -1, 0 or 1"):
        walk_forward_backtest(sample_bars(), lambda history: 2, train_size=4, test_size=2)


def test_walk_forward_requires_data_after_initial_training_window():
    with pytest.raises(ValueError, match="at least one test bar"):
        walk_forward_backtest(sample_bars(4), lambda history: 0, train_size=4, test_size=2)



def test_walk_forward_accepts_numpy_integer_signals():
    result = walk_forward_backtest(
        sample_bars(), lambda history: np.int64(0),
        train_size=4, test_size=2,
    )
    assert result["fold_count"] == 3


def test_walk_forward_rejects_timezone_naive_timestamps():
    frame = sample_bars()
    frame.index = frame.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        walk_forward_backtest(frame, lambda history: 0, train_size=4, test_size=2)
