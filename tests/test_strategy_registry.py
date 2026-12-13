import pandas as pd
import pytest

from quantfund.strategy_registry import StrategyRegistry


def bars(periods=180, trend=1.0):
    index = pd.date_range("2024-01-01", periods=periods, freq="D", tz="UTC")
    close = pd.Series([100 + trend * i for i in range(periods)], index=index, dtype=float)
    return pd.DataFrame({
        "Open": close - 0.2, "High": close + 1,
        "Low": close - 1, "Close": close, "Volume": 1000.0,
    }, index=index)


def test_registry_lists_three_versioned_reviewed_strategies():
    registry = StrategyRegistry()
    metadata = registry.list()
    assert {item["strategy_id"] for item in metadata} == {
        "ema_momentum", "trend_pullback", "volatility_breakout"
    }
    assert all(item["version"] == "1.0.0" for item in metadata)


def test_ema_momentum_emits_long_for_monotonic_uptrend():
    registry = StrategyRegistry()
    assert registry.signal("ema_momentum", bars()) == 1


def test_ema_momentum_emits_short_for_monotonic_downtrend():
    registry = StrategyRegistry()
    assert registry.signal("ema_momentum", bars(trend=-0.4)) == -1


def test_volatility_breakout_defaults_and_parameter_override():
    registry = StrategyRegistry()
    assert registry.resolve_parameters("volatility_breakout") == {"lookback": 20}
    assert registry.resolve_parameters("volatility_breakout", {"lookback": 10}) == {"lookback": 10}


@pytest.mark.parametrize("parameters", [
    {"lookback": 4}, {"lookback": 101}, {"lookback": True},
    {"lookback": 10.5}, {"unexpected": 2},
])
def test_rejects_invalid_or_unknown_strategy_parameters(parameters):
    with pytest.raises(ValueError):
        StrategyRegistry().resolve_parameters("volatility_breakout", parameters)


def test_unknown_strategy_is_rejected():
    with pytest.raises(KeyError):
        StrategyRegistry().get("client_supplied_code")


def test_callback_is_walk_forward_compatible_and_does_not_mutate_history():
    registry = StrategyRegistry()
    callback = registry.callback("ema_momentum")
    frame = bars()
    before = frame.copy(deep=True)
    assert callback(frame) == 1
    pd.testing.assert_frame_equal(frame, before)


def test_insufficient_history_returns_flat_signal():
    assert StrategyRegistry().signal("ema_momentum", bars(50)) == 0
