"""Daily event-driven backtest for one market book (signal research only, no broker access).

Honesty rules built in:
* Signals use only the closed bar of their date.  'close' entries fill at that close;
  'buystop' setups are armed at the close and can only fill on the symbol's NEXT bar.
* Stops are gap-aware: if the bar opens at or below the stop the exit is the open.
* A buy-stop that fills and touches its stop on the same bar is assumed stopped out (worst case).
* Costs are charged on both sides; position size is capped by cash and by a share of the
  20-day traded value; no leverage (cash can never go negative).
* At most `max_positions` open positions; every buy and every sell counts as one order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .strategy_rules import BB8_PARAMS, RSI2_PARAMS, exit_indicators
from .technical import V7_PARAMS


@dataclass
class BookConfig:
    name: str = "EGX"
    max_positions: int = 3
    cost_bps: float = 25.0          # per side: commission + fees + slippage
    initial_capital: float = 100_000.0
    liquidity_cap: float = 0.10     # max share of the 20-day average traded value per entry
    dd_half: float = -0.08          # drawdown guard: half size below -8 %
    dd_pause: float = -0.15         # and no new entries for `pause_sessions` below -15 %
    pause_sessions: int = 20
    max_gap: float = BB8_PARAMS["max_gap"]
    priority: tuple[str, ...] = ("EGX-V7", "EGX-BB8", "US-RSI2")
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None


@dataclass
class Result:
    equity: pd.Series
    trades: pd.DataFrame
    orders_per_month: pd.Series
    config: BookConfig = field(repr=False, default=None)


@dataclass
class _Pos:
    sym: str
    strategy: str
    entry_date: pd.Timestamp
    entry: float
    shares: int
    stop: float
    hh: float
    sessions: int = 0


def _rule_exit(p: _Pos, bar: pd.Series, ind: pd.Series) -> str | None:
    c = bar["close"]
    if p.strategy == "EGX-V7" and p.sessions >= V7_PARAMS["hold_days"]:
        return "time"
    if p.strategy == "EGX-BB8":
        if p.sessions == BB8_PARAMS["check_session"] and c < p.entry:
            return "session5"
        if p.sessions > BB8_PARAMS["check_session"] and c < ind["ema10"]:
            return "ema10"
    if p.strategy == "US-RSI2":
        if c > ind["sma5"]:
            return "sma5"
        if p.sessions >= RSI2_PARAMS["max_hold"]:
            return "time"
    return None


def simulate(daily: dict[str, pd.DataFrame], signals: pd.DataFrame, cfg: BookConfig) -> Result:
    cost = cfg.cost_bps / 10_000
    bars = {s: d.sort_index() for s, d in daily.items()}
    inds = {s: exit_indicators(d) for s, d in bars.items()}
    cal = sorted(set().union(*[d.index for d in bars.values()])) if bars else []
    cal = [t for t in cal if (cfg.start is None or t >= cfg.start) and (cfg.end is None or t <= cfg.end)]
    prio = {s: i for i, s in enumerate(cfg.priority)}

    close_sig: dict[pd.Timestamp, list[dict]] = {}
    stop_sig: dict[pd.Timestamp, list[dict]] = {}
    if signals is not None and len(signals):
        for r in signals.to_dict("records"):
            if r["symbol"] not in bars:
                continue
            if r["entry_type"] == "close":
                close_sig.setdefault(pd.Timestamp(r["date"]), []).append(r)
            else:
                idx = bars[r["symbol"]].index
                k = idx.searchsorted(pd.Timestamp(r["date"]), side="right")
                if k < len(idx):
                    stop_sig.setdefault(idx[k], []).append(r)

    cash, peak = cfg.initial_capital, cfg.initial_capital
    equity_prev = cash
    pause_left = 0
    pos: dict[str, _Pos] = {}
    last_px: dict[str, float] = {}
    trades, orders, eq = [], [], []

    def close_pos(p: _Pos, t, px, reason):
        nonlocal cash
        cash += p.shares * px * (1 - cost)
        pnl = p.shares * (px * (1 - cost) - p.entry * (1 + cost))
        trades.append({"symbol": p.sym, "strategy": p.strategy, "entry_date": p.entry_date, "exit_date": t,
                           "entry": p.entry, "exit": px, "shares": p.shares, "pnl": pnl,
                           "ret_pct": 100 * pnl / (p.shares * p.entry * (1 + cost)), "reason": reason,
                           "sessions": p.sessions})
        orders.append(t)
        pos.pop(p.sym, None)

    def rank(c):
        return (prio.get(c["strategy"], 99), -(c.get("score") or 0))

    for t in cal:
        # 1) exits on today's bar
        for p in list(pos.values()):
            d = bars[p.sym]
            if t not in d.index:
                continue
            bar, ind = d.loc[t], inds[p.sym].loc[t]
            p.sessions += 1
            if np.isfinite(p.stop) and bar["open"] <= p.stop:
                close_pos(p, t, bar["open"], "stop_gap")
                continue
            if np.isfinite(p.stop) and bar["low"] <= p.stop:
                close_pos(p, t, p.stop, "stop")
                continue
            why = _rule_exit(p, bar, ind)
            if why:
                close_pos(p, t, bar["close"], why)
                continue
            p.hh = max(p.hh, bar["high"])
            if p.strategy == "EGX-V7" and p.hh >= p.entry * (1 + V7_PARAMS["trail_trigger_pct"] / 100):
                p.stop = max(p.stop, p.hh * (1 - V7_PARAMS["trail_pct"] / 100))

        # 2) drawdown guard, from yesterday's close equity
        dd = equity_prev / peak - 1
        if pause_left == 0 and dd <= cfg.dd_pause:
            pause_left = cfg.pause_sessions
        size_mult = 0.5 if dd <= cfg.dd_half else 1.0

        # 3) entries: yesterday's buy-stops first (intraday), then today's close entries
        if pause_left == 0:
            for kind, cands in (("buystop", stop_sig.get(t, [])), ("close", close_sig.get(t, []))):
                for c in sorted(cands, key=rank):
                    if len(pos) >= cfg.max_positions or c["symbol"] in pos:
                        continue
                    d = bars[c["symbol"]]
                    if t not in d.index:
                        continue
                    bar = d.loc[t]
                    if kind == "buystop":
                        pivot = c["entry_ref"]
                        if bar["open"] > pivot * (1 + cfg.max_gap) or bar["high"] < pivot:
                            continue
                        px = max(bar["open"], pivot)
                    else:
                        px = bar["close"]
                    budget = min(equity_prev / cfg.max_positions * size_mult, cash / (1 + cost))
                    turn = c.get("turnover20")
                    if turn and np.isfinite(turn):
                        budget = min(budget, cfg.liquidity_cap * turn)
                    shares = math.floor(budget / px) if px > 0 else 0
                    if shares <= 0:
                        continue
                    cash -= shares * px * (1 + cost)
                    orders.append(t)
                    stop = c["stop"] if c["stop"] is not None else np.nan
                    p = _Pos(c["symbol"], c["strategy"], t, px, shares, float(stop), bar["high"])
                    pos[p.sym] = p
                    if kind == "buystop" and np.isfinite(p.stop) and bar["low"] <= p.stop:
                        close_pos(p, t, p.stop, "stop_same_day")
        else:
            pause_left -= 1
            if pause_left == 0:
                peak = equity_prev  # resume with a fresh peak so the guard does not re-fire at once

        # 4) mark to market at the close
        for s, d in bars.items():
            if t in d.index:
                last_px[s] = d.at[t, "close"]
        equity_prev = cash + sum(p.shares * last_px.get(p.sym, p.entry) for p in pos.values())
        peak = max(peak, equity_prev)
        eq.append((t, equity_prev))

    equity = pd.Series(dict(eq), dtype=float)
    tr = pd.DataFrame(trades)
    opm = pd.Series(1, index=pd.DatetimeIndex(orders)).groupby(pd.Grouper(freq="MS")).sum() \
        if orders else pd.Series(dtype=float)
    return Result(equity=equity, trades=tr, orders_per_month=opm, config=cfg)
