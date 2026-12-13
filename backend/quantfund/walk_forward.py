"""Leakage-resistant expanding-window walk-forward evaluation."""
from __future__ import annotations

from collections.abc import Callable
from numbers import Integral

import pandas as pd

from .backtesting import run_backtest
from .indicators import validate_ohlcv

SignalFunction = Callable[[pd.DataFrame], int]


def walk_forward_backtest(
    frame: pd.DataFrame,
    signal_function: SignalFunction,
    *,
    train_size: int,
    test_size: int,
    step_size: int | None = None,
    backtest_parameters: dict | None = None,
) -> dict:
    """Evaluate sequential test windows with signals computed from past data only.

    The signal function receives a copy of history ending at the decision bar and
    must return -1, 0 or +1 for that final bar. For each fold, the final training
    bar is included as a signal-only context row so its close signal can enter at
    the first test bar's open. Each fold starts with independent initial equity;
    fold returns must not be interpreted as one compounded portfolio track.
    """
    validate_ohlcv(frame)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Walk-forward data must use a DatetimeIndex")
    if frame.index.tz is None:
        raise ValueError("Walk-forward timestamps must be timezone-aware")
    if not callable(signal_function):
        raise ValueError("signal_function must be callable")
    if isinstance(train_size, bool) or not isinstance(train_size, int) or train_size < 2:
        raise ValueError("train_size must be an integer of at least 2")
    if isinstance(test_size, bool) or not isinstance(test_size, int) or test_size < 1:
        raise ValueError("test_size must be a positive integer")
    if step_size is None:
        step_size = test_size
    if isinstance(step_size, bool) or not isinstance(step_size, int) or step_size < 1:
        raise ValueError("step_size must be a positive integer")
    if len(frame) <= train_size:
        raise ValueError("Dataset must contain at least one test bar after train_size")

    parameters = dict(backtest_parameters or {})
    if "signal_column" in parameters:
        raise ValueError("signal_column is managed by the walk-forward evaluator")
    fold_results = []

    for fold_number, test_start in enumerate(range(train_size, len(frame), step_size), start=1):
        test_end = min(test_start + test_size, len(frame))
        fold = frame.iloc[test_start - 1:test_end].copy()
        signals = []
        for local_position in range(len(fold)):
            global_end = test_start - 1 + local_position
            history = frame.iloc[:global_end + 1].copy()
            signal = signal_function(history)
            if isinstance(signal, bool) or not isinstance(signal, Integral) or int(signal) not in (-1, 0, 1):
                raise ValueError("signal_function must return integer -1, 0 or 1")
            signals.append(int(signal))
        fold["signal"] = signals
        result = run_backtest(fold, signal_column="signal", **parameters)
        fold_results.append({
            "fold": fold_number,
            "train_start": frame.index[0].isoformat(),
            "train_end": frame.index[test_start - 1].isoformat(),
            "test_start": frame.index[test_start].isoformat(),
            "test_end": frame.index[test_end - 1].isoformat(),
            "train_bars": test_start,
            "test_bars": test_end - test_start,
            "result": result,
        })

    returns = [item["result"]["net_return_pct"] for item in fold_results]
    trade_count = sum(item["result"]["trade_count"] for item in fold_results)
    all_trades = [trade for item in fold_results for trade in item["result"]["trades"]]
    wins = sum(trade["net_pnl"] > 0 for trade in all_trades)
    return {
        "mode": "walk_forward_backtest_only",
        "validation": "expanding_window; signal function sees history through decision bar only",
        "fold_accounting": "independent initial equity per fold; returns are not compounded",
        "train_size_initial": train_size,
        "test_size": test_size,
        "step_size": step_size,
        "fold_count": len(fold_results),
        "total_test_bars": sum(item["test_bars"] for item in fold_results),
        "trade_count": trade_count,
        "mean_fold_return_pct": round(sum(returns) / len(returns), 4),
        "median_fold_return_pct": round(float(pd.Series(returns).median()), 4),
        "aggregate_trade_win_rate_pct": round(wins / trade_count * 100, 2) if trade_count else 0.0,
        "folds": fold_results,
        "warning": "Research validation only. The strategy callback must itself avoid future information and document fitting or parameter selection. Use a separate untouched holdout after model selection.",
    }
