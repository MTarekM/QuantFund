"""Strategy walk-forward evaluation, benchmark comparison and holdout validation."""
from __future__ import annotations

import pandas as pd

from .strategy_registry import StrategyRegistry
from .walk_forward import walk_forward_backtest


def _attach_benchmark(frame: pd.DataFrame, result: dict, parameters: dict) -> dict:
    fee = float(parameters.get("fee_bps", 5.0)) / 10_000
    slippage = float(parameters.get("slippage_bps", 5.0)) / 10_000
    benchmark_returns = []
    for fold in result["folds"]:
        start = frame.index.get_loc(pd.Timestamp(fold["test_start"]))
        end = frame.index.get_loc(pd.Timestamp(fold["test_end"]))
        test = frame.iloc[start:end + 1]
        entry = float(test.Open.iloc[0]) * (1 + slippage)
        exit_price = float(test.Close.iloc[-1]) * (1 - slippage)
        net_multiple = (exit_price * (1 - fee)) / (entry * (1 + fee))
        benchmark_returns.append((net_multiple - 1) * 100)

    benchmark_mean = sum(benchmark_returns) / len(benchmark_returns)
    strategy_mean = result["mean_fold_return_pct"]
    result["comparison"] = {
        "benchmark": "long_only_buy_and_hold_per_test_fold",
        "benchmark_mean_fold_return_pct": round(benchmark_mean, 4),
        "flat_mean_fold_return_pct": 0.0,
        "strategy_minus_benchmark_pct_points": round(strategy_mean - benchmark_mean, 4),
        "fold_benchmark_returns_pct": [round(value, 4) for value in benchmark_returns],
        "benchmark_cost_assumptions": {
            "round_trip_fee_bps": round(fee * 20_000, 4),
            "round_trip_slippage_bps": round(slippage * 20_000, 4),
            "exposure": "fully invested long-only reference; no leverage",
        },
    }
    return result


def _validate_backtest_parameters(backtest_parameters: dict | None) -> dict:
    parameters = dict(backtest_parameters or {})
    allowed = {
        "initial_equity", "risk_fraction", "max_notional_fraction",
        "stop_pct", "target_pct", "fee_bps", "slippage_bps",
    }
    unknown = set(parameters) - allowed
    if unknown:
        raise ValueError(f"Unknown backtest parameters: {sorted(unknown)}")
    return parameters


def evaluate_registered_strategy(
    frame: pd.DataFrame,
    *,
    registry: StrategyRegistry,
    strategy_id: str,
    strategy_parameters: dict | None,
    train_size: int,
    test_size: int,
    step_size: int | None = None,
    backtest_parameters: dict | None = None,
) -> dict:
    """Evaluate an allowlisted strategy and compare OOS folds with flat and buy/hold."""
    definition = registry.get(strategy_id)
    resolved = registry.resolve_parameters(strategy_id, strategy_parameters)
    if isinstance(train_size, bool) or not isinstance(train_size, int) or train_size < 100:
        raise ValueError("train_size must be an integer of at least 100 bars")
    parameters = _validate_backtest_parameters(backtest_parameters)

    result = walk_forward_backtest(
        frame,
        registry.callback(strategy_id, resolved),
        train_size=train_size,
        test_size=test_size,
        step_size=step_size,
        backtest_parameters=parameters,
    )
    _attach_benchmark(frame, result, parameters)
    result["strategy"] = {
        "strategy_id": definition.strategy_id,
        "version": definition.version,
        "name": definition.name,
        "resolved_parameters": resolved,
    }
    result["validation_status"] = "research_only_unverified_data"
    result["warning"] = (
        "Out-of-sample historical research only. Buy-and-hold is a simple long-only "
        "reference, not a risk-matched portfolio benchmark. Fold returns use independent "
        "initial equity and are not compounded. User-supplied data provenance remains "
        "unverified; results do not authorize paper orders or predict future returns."
    )
    return result


def evaluate_with_untouched_holdout(
    frame: pd.DataFrame,
    *,
    registry: StrategyRegistry,
    strategy_id: str,
    strategy_parameters: dict | None,
    development_train_size: int,
    development_test_size: int,
    holdout_size: int,
    development_step_size: int | None = None,
    backtest_parameters: dict | None = None,
) -> dict:
    """Evaluate on development folds, then run exactly one final untouched holdout fold."""
    if isinstance(holdout_size, bool) or not isinstance(holdout_size, int) or holdout_size < 1:
        raise ValueError("holdout_size must be a positive integer")
    development_length = len(frame) - holdout_size
    if development_length <= development_train_size:
        raise ValueError("Dataset must leave at least one development test bar after training")
    if development_train_size < 100:
        raise ValueError("development_train_size must be at least 100 bars")

    definition = registry.get(strategy_id)
    resolved = registry.resolve_parameters(strategy_id, strategy_parameters)
    parameters = _validate_backtest_parameters(backtest_parameters)
    development = frame.iloc[:development_length].copy()
    development_result = evaluate_registered_strategy(
        development,
        registry=registry,
        strategy_id=strategy_id,
        strategy_parameters=resolved,
        train_size=development_train_size,
        test_size=development_test_size,
        step_size=development_step_size,
        backtest_parameters=parameters,
    )
    holdout_result = walk_forward_backtest(
        frame,
        registry.callback(strategy_id, resolved),
        train_size=development_length,
        test_size=holdout_size,
        step_size=holdout_size,
        backtest_parameters=parameters,
    )
    _attach_benchmark(frame, holdout_result, parameters)
    holdout_result["strategy"] = {
        "strategy_id": definition.strategy_id,
        "version": definition.version,
        "name": definition.name,
        "resolved_parameters": resolved,
    }
    holdout_result["validation_status"] = "untouched_holdout_unverified_data"

    return {
        "mode": "walk_forward_plus_untouched_holdout",
        "strategy": holdout_result["strategy"],
        "development": development_result,
        "holdout": holdout_result,
        "trade_count": holdout_result["trade_count"],
        "trades": holdout_result["folds"][0]["result"]["trades"],
        "holdout_policy": (
            "The final chronological holdout is evaluated once after strategy and parameters "
            "are fixed. Do not tune or select strategies using these holdout results."
        ),
        "validation_status": "untouched_holdout_unverified_data",
        "warning": (
            "Research validation only. The holdout is a single final chronological fold, "
            "not proof of future performance. Data provenance is unverified; this result "
            "does not authorize paper orders."
        ),
    }
