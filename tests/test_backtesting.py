import pandas as pd
import pytest

from quantfund.backtesting import run_backtest


def bars():
    idx = pd.date_range("2025-01-01", periods=5, freq="4h", tz="UTC")
    return pd.DataFrame({
        "Open": [100, 100, 100, 100, 100],
        "High": [101, 103, 101, 101, 101],
        "Low": [99, 99, 97, 99, 99],
        "Close": [100, 102, 98, 100, 100],
        "Volume": [1000] * 5,
        "signal": [1, 0, 0, 0, 0],
    }, index=idx)


def test_signal_enters_on_next_bar_open_and_respects_stop_first():
    result = run_backtest(bars(), fee_bps=0, slippage_bps=0)
    assert result["trade_count"] == 1
    trade = result["trades"][0]
    assert trade["entry_time"] == bars().index[1].isoformat()
    assert trade["exit_reason"] == "stop"
    assert trade["net_pnl"] < 0


def test_costs_reduce_profit():
    frame = bars()
    frame.loc[frame.index[2], ["High", "Low", "Close"]] = [105, 101, 104]
    no_cost = run_backtest(frame, fee_bps=0, slippage_bps=0)
    with_cost = run_backtest(frame, fee_bps=10, slippage_bps=10)
    assert with_cost["final_equity"] < no_cost["final_equity"]


def test_rejects_non_causal_or_invalid_signals():
    frame = bars()
    frame["signal"] = 2
    with pytest.raises(ValueError, match="only -1, 0 or 1"):
        run_backtest(frame)


def test_empty_trades_return_initial_equity():
    frame = bars()
    frame["signal"] = 0
    result = run_backtest(frame)
    assert result["trade_count"] == 0
    assert result["final_equity"] == result["initial_equity"]
