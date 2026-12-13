"""Conservative single-position OHLCV backtester for research, never execution.

Signals are observed at bar close and filled no earlier than the next bar open.
If stop and target are both touched in one bar, stop is assumed to occur first.
"""
from __future__ import annotations

import math

import pandas as pd

from .indicators import validate_ohlcv


def run_backtest(
    frame: pd.DataFrame,
    *,
    signal_column: str = "signal",
    initial_equity: float = 100_000.0,
    risk_fraction: float = 0.005,
    max_notional_fraction: float = 0.05,
    stop_pct: float = 0.02,
    target_pct: float = 0.04,
    fee_bps: float = 5.0,
    slippage_bps: float = 5.0,
) -> dict:
    """Backtest -1/0/+1 close signals with next-open entries and fixed brackets."""
    validate_ohlcv(frame)
    if signal_column not in frame:
        raise ValueError(f"Missing signal column: {signal_column}")
    numeric = [initial_equity, risk_fraction, max_notional_fraction,
               stop_pct, target_pct, fee_bps, slippage_bps]
    if not all(math.isfinite(float(x)) for x in numeric):
        raise ValueError("Backtest parameters must be finite")
    if initial_equity <= 0 or not 0 < risk_fraction <= 1:
        raise ValueError("Initial equity and risk fraction must be positive")
    if not 0 < max_notional_fraction <= 1 or stop_pct <= 0 or target_pct <= 0:
        raise ValueError("Notional fraction, stop and target parameters are invalid")
    if fee_bps < 0 or slippage_bps < 0 or slippage_bps >= 10_000:
        raise ValueError("Costs must be non-negative and slippage below 10000 bps")
    signals = pd.to_numeric(frame[signal_column], errors="coerce")
    if signals.isna().any() or not signals.isin([-1, 0, 1]).all():
        raise ValueError("Signals must contain only -1, 0 or 1")

    equity = float(initial_equity)
    trades: list[dict] = []
    position = None
    slip = slippage_bps / 10_000
    fee = fee_bps / 10_000

    def close_position(raw_exit: float, timestamp, reason: str):
        nonlocal equity, position
        direction = position["direction"]
        exit_price = raw_exit * (1 - slip if direction == 1 else 1 + slip)
        gross = (exit_price - position["entry"]) * position["quantity"] * direction
        fees = fee * (position["entry"] * position["quantity"] +
                      exit_price * position["quantity"])
        net = gross - fees
        equity += net
        trades.append({
            "entry_time": position["entry_time"].isoformat(),
            "exit_time": timestamp.isoformat(),
            "direction": "long" if direction == 1 else "short",
            "entry_price": round(position["entry"], 6),
            "exit_price": round(exit_price, 6),
            "quantity": round(position["quantity"], 6),
            "gross_pnl": round(gross, 2),
            "fees": round(fees, 2),
            "net_pnl": round(net, 2),
            "exit_reason": reason,
            "equity_after": round(equity, 2),
        })
        position = None

    # The final bar cannot generate a new entry because no subsequent open exists.
    for i in range(1, len(frame)):
        row = frame.iloc[i]
        timestamp = frame.index[i]
        opened_this_bar = False
        if position is None:
            direction = int(signals.iloc[i - 1])
            if direction:
                raw_entry = float(row.Open)
                entry = raw_entry * (1 + slip if direction == 1 else 1 - slip)
                stop_distance = entry * stop_pct
                risk_budget = equity * risk_fraction
                quantity_by_risk = risk_budget / stop_distance
                quantity_by_cap = equity * max_notional_fraction / entry
                quantity = min(quantity_by_risk, quantity_by_cap)
                if quantity > 0 and math.isfinite(quantity):
                    position = {
                        "direction": direction,
                        "entry": entry,
                        "entry_time": timestamp,
                        "quantity": quantity,
                        "stop": entry - stop_distance if direction == 1 else entry + stop_distance,
                        "target": entry + entry * target_pct if direction == 1
                                  else entry - entry * target_pct,
                    }
                    opened_this_bar = True

        if position is not None:
            direction = position["direction"]
            stop, target = position["stop"], position["target"]
            if direction == 1:
                if not opened_this_bar and row.Open <= stop:
                    close_position(float(row.Open), timestamp, "stop_gap")
                elif row.Low <= stop and row.High >= target:
                    close_position(stop, timestamp, "stop_and_target_same_bar_stop_first")
                elif row.Low <= stop:
                    close_position(stop, timestamp, "stop")
                elif row.High >= target:
                    close_position(target, timestamp, "target")
            else:
                if not opened_this_bar and row.Open >= stop:
                    close_position(float(row.Open), timestamp, "stop_gap")
                elif row.High >= stop and row.Low <= target:
                    close_position(stop, timestamp, "stop_and_target_same_bar_stop_first")
                elif row.High >= stop:
                    close_position(stop, timestamp, "stop")
                elif row.Low <= target:
                    close_position(target, timestamp, "target")

    if position is not None:
        last = frame.iloc[-1]
        close_position(float(last.Close), frame.index[-1], "end_of_data")

    pnls = [trade["net_pnl"] for trade in trades]
    wins = sum(pnl > 0 for pnl in pnls)
    gross_profit = sum(pnl for pnl in pnls if pnl > 0)
    gross_loss = -sum(pnl for pnl in pnls if pnl < 0)
    peak = float(initial_equity)
    max_drawdown = 0.0
    for value in [float(initial_equity), *[t["equity_after"] for t in trades]]:
        peak = max(peak, value)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - value) / peak)
    return {
        "mode": "backtest_only",
        "signal_timing": "bar_close; entry at next bar open",
        "intrabar_policy": "stop first when stop and target are both touched",
        "initial_equity": round(initial_equity, 2),
        "final_equity": round(equity, 2),
        "net_return_pct": round((equity / initial_equity - 1) * 100, 4),
        "trade_count": len(trades),
        "win_rate_pct": round(wins / len(trades) * 100, 2) if trades else 0.0,
        "profit_factor": round(gross_profit / gross_loss, 4) if gross_loss else None,
        "max_drawdown_pct": round(max_drawdown * 100, 4),
        "costs": {"fee_bps_per_side": fee_bps, "slippage_bps_per_side": slippage_bps},
        "trades": trades,
        "warning": "Historical simulation only. Results depend on data quality and fill assumptions; not a forecast or trade instruction.",
    }
