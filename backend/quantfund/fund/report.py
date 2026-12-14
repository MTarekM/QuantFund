"""Performance metrics, walk-forward meta-selection and the markdown report."""
from __future__ import annotations

import numpy as np
import pandas as pd


def metrics(equity: pd.Series, trades: pd.DataFrame | None = None,
            orders_per_month: pd.Series | None = None) -> dict:
    equity = equity.dropna()
    if len(equity) < 2:
        return {}
    days = max((equity.index[-1] - equity.index[0]).days, 1)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    rets = equity.pct_change().dropna()
    dd = (equity / equity.cummax() - 1).min()
    out = {"start": equity.index[0].date(), "end": equity.index[-1].date(),
               "total_return_pct": 100 * total,
               "cagr_pct": 100 * ((1 + total) ** (365.25 / days) - 1) if total > -1 else -100.0,
               "max_drawdown_pct": 100 * dd,
               "sharpe": float(np.sqrt(252) * rets.mean() / rets.std()) if rets.std() > 0 else 0.0}
    if trades is not None and len(trades):
        wins, losses = trades[trades.pnl > 0], trades[trades.pnl <= 0]
        out.update(trades=len(trades), win_rate_pct=100 * len(wins) / len(trades),
                   avg_win_pct=wins.ret_pct.mean() if len(wins) else 0.0,
                   avg_loss_pct=losses.ret_pct.mean() if len(losses) else 0.0,
                   profit_factor=(wins.pnl.sum() / -losses.pnl.sum()) if losses.pnl.sum() < 0
                   else float("inf"))
    elif trades is not None:
        out.update(trades=0)
    if orders_per_month is not None and len(orders_per_month):
        out.update(orders_per_month_avg=float(orders_per_month.mean()),
                   orders_per_month_max=int(orders_per_month.max()))
    return out


def window(equity: pd.Series, trades: pd.DataFrame, start=None, end=None):
    e = equity.loc[start:end]
    if trades is None or not len(trades):
        return e, trades
    m = pd.Series(True, index=trades.index)
    if start is not None:
        m &= trades.entry_date >= pd.Timestamp(start)
    if end is not None:
        m &= trades.entry_date <= pd.Timestamp(end)
    return e, trades[m]


def buy_and_hold(bench: pd.DataFrame | None, index: pd.DatetimeIndex) -> pd.Series | None:
    if bench is None or bench.empty or not len(index):
        return None
    c = bench["close"].reindex(index, method="ffill").dropna()
    return c / c.iloc[0] if len(c) else None


def walk_forward_select(curves: dict[str, pd.Series], lookback_q: int = 4) -> tuple[pd.Series, list]:
    """Each quarter, hold the variant whose return over the previous `lookback_q` quarters was best.

    Only past quarters are used for the choice.  Approximation: switching uses the variants'
    daily returns, as if positions moved between books at the quarter boundary.
    """
    df = pd.DataFrame(curves).ffill().dropna()
    if df.empty:
        return pd.Series(dtype=float), []
    rets = df.pct_change().fillna(0)
    q = df.index.to_period("Q")
    quarters = sorted(set(q))
    out, picks = [], []
    for i, qq in enumerate(quarters):
        past = [x for x in quarters[max(0, i - lookback_q):i]]
        if len(past) < 2:
            pick = None  # not enough history: stay in cash
        else:
            m = q.isin(past)
            perf = (1 + rets[m]).prod() - 1
            pick = perf.idxmax()
        picks.append((str(qq), pick or "cash"))
        r = rets.loc[q == qq, pick] if pick else pd.Series(0.0, index=df.index[q == qq])
        out.append(r)
    eq = (1 + pd.concat(out)).cumprod() * 1.0
    return eq, picks


def _fmt(v):
    if isinstance(v, float):
        return "inf" if v == float("inf") else f"{v:,.2f}"
    return str(v)


def table(rows: dict[str, dict], cols: list[str]) -> str:
    head = "| run | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    body = "".join("| " + name + " | " + " | ".join(_fmt(m.get(c, "")) for c in cols) + " |\n"
                   for name, m in rows.items())
    return head + body


def snapshot_forward_test(daily: dict[str, pd.DataFrame], ranking: pd.DataFrame,
                          asof, end=None, bench: pd.DataFrame | None = None,
                          cost_bps: float = 25.0) -> dict[str, dict]:
    """Point-in-time test of one dated fundamental ranking.

    Each stock is bought at the OPEN of the first session after `asof` (the ranking used data up
    to `asof`) and valued at the last close up to `end`, costs on both sides, equal weight.
    """
    asof = pd.Timestamp(asof)
    cost = cost_bps / 10_000
    rets = {}
    for t in ranking["ticker"].astype(str).str.upper():
        d = daily.get(t)
        if d is None:
            continue
        d = d.loc[d.index > asof]
        if end is not None:
            d = d.loc[:pd.Timestamp(end)]
        if len(d) < 2:
            continue
        rets[t] = (d["close"].iloc[-1] * (1 - cost)) / (d["open"].iloc[0] * (1 + cost)) - 1
    r = ranking.assign(ticker=ranking["ticker"].astype(str).str.upper())
    r["ret"] = r["ticker"].map(rets)
    groups = {"Top 3 by rank": r.nsmallest(3, "rank"),
              "Buy (top 15)": r[r["label"] == "Buy"], "Watch (16-40)": r[r["label"] == "Watch"],
              "DontBuy": r[r["label"] == "DontBuy"], "All ranked": r[r["rank"].notna()]}
    out = {}
    for name, g in groups.items():
        x = g["ret"].dropna()
        if len(x):
            out[name] = {"stocks": len(x), "avg_return_pct": 100 * x.mean(),
                         "median_return_pct": 100 * x.median(), "pct_up": 100 * (x > 0).mean()}
    if bench is not None and not bench.empty:
        b = bench.loc[bench.index > asof]
        if end is not None:
            b = b.loc[:pd.Timestamp(end)]
        if len(b) > 1:
            out["EGX30 (index)"] = {"avg_return_pct": 100 * (b["close"].iloc[-1] / b["open"].iloc[0] - 1)}
    return out
