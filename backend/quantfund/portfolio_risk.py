"""Long-only, daily-rebalanced historical portfolio risk analytics."""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd

from .indicators import validate_ohlcv


def analyze_portfolio_risk(
    frames: Mapping[str, pd.DataFrame],
    *,
    weights: Mapping[str, float] | None = None,
    initial_equity: float = 100_000.0,
    periods_per_year: int = 252,
) -> dict:
    """Calculate historical risk from synchronized daily OHLCV close series.

    Weights are long-only, non-negative, and sum to at most 1. Unallocated weight
    is cash earning zero. Weights are reset to target at each close (daily
    rebalancing); no fees, taxes, spread, slippage or market impact are included.
    """
    if not isinstance(frames, Mapping) or not frames:
        raise ValueError("At least one symbol dataset is required")
    symbols = list(frames)
    if len(symbols) > 25 or len(set(symbols)) != len(symbols):
        raise ValueError("Provide between 1 and 25 unique symbols")
    if isinstance(initial_equity, (bool, np.bool_)) or not isinstance(initial_equity, (int, float, np.integer, np.floating)):
        raise ValueError("initial_equity must be numeric")
    initial_equity = float(initial_equity)
    if not math.isfinite(initial_equity) or initial_equity <= 0:
        raise ValueError("initial_equity must be a finite positive number")
    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, int) or periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer")

    close_series = {}
    for symbol, frame in frames.items():
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("Symbol identifiers must be non-empty strings")
        validate_ohlcv(frame)
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise ValueError(f"{symbol} timestamps must be timezone-aware")
        numeric_ohlcv = frame[["Open", "High", "Low", "Close", "Volume"]].to_numpy(dtype=float)
        if not np.isfinite(numeric_ohlcv).all():
            raise ValueError(f"{symbol} OHLCV values must be finite")
        index = frame.index.tz_convert("UTC")
        close = pd.Series(frame["Close"].astype(float).to_numpy(), index=index, name=symbol)
        if not np.isfinite(close.to_numpy()).all() or (close <= 0).any():
            raise ValueError(f"{symbol} close prices must be finite and positive")
        close_series[symbol] = close

    prices = pd.concat(list(close_series.values()), axis=1, join="inner").dropna()
    prices = prices.sort_index()
    if len(prices) < 31:
        raise ValueError("At least 31 synchronized daily closes are required for risk analysis")
    if prices.index.has_duplicates:
        raise ValueError("Synchronized dataset timestamps must be unique")

    if weights is None:
        target_weights = {symbol: 1.0 / len(symbols) for symbol in symbols}
    else:
        if not isinstance(weights, Mapping) or set(weights) != set(symbols):
            raise ValueError("weights must contain exactly one value for every supplied symbol")
        target_weights = {}
        for symbol, value in weights.items():
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(float(value)):
                raise ValueError(f"Weight for {symbol} must be finite")
            if value < 0:
                raise ValueError("Short weights are not supported by this long-only risk model")
            target_weights[symbol] = float(value)
    total_weight = sum(target_weights.values())
    if total_weight <= 0 or total_weight > 1.0 + 1e-9:
        raise ValueError("Long-only weights must sum to a value greater than 0 and no more than 1")
    total_weight = min(total_weight, 1.0)

    asset_returns = prices.pct_change(fill_method=None).dropna()
    weight_series = pd.Series(target_weights, dtype=float)
    portfolio_returns = asset_returns.mul(weight_series, axis=1).sum(axis=1)
    if not np.isfinite(portfolio_returns.to_numpy()).all():
        raise ValueError("Portfolio return series contains non-finite values")

    equity = float(initial_equity) * (1 + portfolio_returns).cumprod()
    running_peak = equity.cummax().clip(lower=float(initial_equity))
    drawdown = equity.div(running_peak) - 1
    mean_return = float(portfolio_returns.mean())
    daily_volatility = float(portfolio_returns.std(ddof=1))
    annualized_volatility = daily_volatility * math.sqrt(periods_per_year)
    sharpe = (
        mean_return / daily_volatility * math.sqrt(periods_per_year)
        if daily_volatility > 0 else None
    )
    annualized_return = (
        (float(equity.iloc[-1]) / float(initial_equity)) ** (periods_per_year / len(portfolio_returns)) - 1
        if float(equity.iloc[-1]) > 0 else None
    )

    stress_scenarios = {}
    for scenario, shock in (
        ("parallel_down_5_pct", -0.05),
        ("parallel_down_10_pct", -0.10),
        ("parallel_down_20_pct", -0.20),
        ("parallel_up_5_pct", 0.05),
    ):
        portfolio_shock = total_weight * shock
        stress_scenarios[scenario] = {
            "portfolio_return_pct": round(portfolio_shock * 100, 4),
            "pnl": round(float(initial_equity) * portfolio_shock, 2),
            "equity_after": round(float(initial_equity) * (1 + portfolio_shock), 2),
        }

    risk_metrics = {}
    for confidence in (0.95, 0.99):
        quantile = float(portfolio_returns.quantile(1 - confidence))
        tail = portfolio_returns[portfolio_returns <= quantile]
        risk_metrics[f"historical_var_{int(confidence * 100)}_pct"] = round(-quantile * 100, 4)
        risk_metrics[f"historical_cvar_{int(confidence * 100)}_pct"] = round(-float(tail.mean()) * 100, 4)

    return {
        "mode": "historical_portfolio_risk_only",
        "symbols": symbols,
        "weights": {symbol: round(value, 8) for symbol, value in target_weights.items()},
        "cash_weight_pct": round((1 - total_weight) * 100, 4),
        "gross_exposure_pct": round(total_weight * 100, 4),
        "initial_equity": round(float(initial_equity), 2),
        "final_equity": round(float(equity.iloc[-1]), 2),
        "cumulative_return_pct": round((float(equity.iloc[-1]) / float(initial_equity) - 1) * 100, 4),
        "annualized_return_pct": round(annualized_return * 100, 4) if annualized_return is not None else None,
        "annualized_volatility_pct": round(annualized_volatility * 100, 4),
        "sharpe_ratio_zero_risk_free": round(sharpe, 4) if sharpe is not None else None,
        "maximum_drawdown_pct": round(float(drawdown.min()) * 100, 4),
        "observations": int(len(portfolio_returns)),
        "common_start": prices.index[0].isoformat(),
        "common_end": prices.index[-1].isoformat(),
        "periods_per_year": periods_per_year,
        "rebalance_assumption": "daily close rebalancing to target weights",
        "costs_included": False,
        "stress_scenarios": stress_scenarios,
        "correlation_matrix": {
            symbol: {
                other: (
                    round(float(asset_returns[symbol].corr(asset_returns[other])), 6)
                    if pd.notna(asset_returns[symbol].corr(asset_returns[other])) else None
                )
                for other in symbols
            }
            for symbol in symbols
        },
        **risk_metrics,
        "warning": (
            "Historical risk analysis only. Assumes synchronized close-to-close returns, "
            "daily rebalancing and zero cash yield. Excludes commissions, taxes, spread, "
            "slippage, market impact, corporate-action verification and liquidity constraints. "
            "All supplied datasets remain unverified; this analysis cannot authorize orders."
        ),
        "execution_authority": "none",
    }
