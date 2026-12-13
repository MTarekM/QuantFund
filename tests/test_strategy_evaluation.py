import pandas as pd
import pytest

from quantfund.strategy_evaluation import evaluate_registered_strategy
from quantfund.strategy_registry import StrategyRegistry


def sample_bars(count=240):
    index = pd.date_range("2024-01-01", periods=count, freq="D", tz="UTC")
    close = pd.Series([100 + i * 0.4 for i in range(count)], index=index, dtype=float)
    return pd.DataFrame({
        "Open": close - 0.1,
        "High": close + 1,
        "Low": close - 1,
        "Close": close,
        "Volume": 1000.0,
    }, index=index)


def test_evaluation_compares_strategy_to_buy_and_hold_and_flat():
    result = evaluate_registered_strategy(
        sample_bars(), registry=StrategyRegistry(), strategy_id="ema_momentum",
        strategy_parameters={}, train_size=120, test_size=40, step_size=40,
        backtest_parameters={"fee_bps": 0, "slippage_bps": 0},
    )
    assert result["fold_count"] == 3
    assert result["comparison"]["benchmark"] == "long_only_buy_and_hold_per_test_fold"
    assert len(result["comparison"]["fold_benchmark_returns_pct"]) == 3
    assert result["comparison"]["flat_mean_fold_return_pct"] == 0
    assert result["strategy"]["version"] == "1.0.0"
    assert result["validation_status"] == "research_only_unverified_data"


def test_evaluation_rejects_insufficient_training_history():
    with pytest.raises(ValueError, match="at least 100"):
        evaluate_registered_strategy(
            sample_bars(), registry=StrategyRegistry(), strategy_id="ema_momentum",
            strategy_parameters={}, train_size=80, test_size=40,
        )


def test_evaluation_rejects_unknown_backtest_parameter():
    with pytest.raises(ValueError, match="Unknown backtest parameters"):
        evaluate_registered_strategy(
            sample_bars(), registry=StrategyRegistry(), strategy_id="ema_momentum",
            strategy_parameters={}, train_size=120, test_size=40,
            backtest_parameters={"signal_column": "injected"},
        )


def test_evaluation_rejects_unknown_strategy():
    with pytest.raises(KeyError):
        evaluate_registered_strategy(
            sample_bars(), registry=StrategyRegistry(), strategy_id="not_registered",
            strategy_parameters={}, train_size=120, test_size=40,
        )
