"""Technical scanner agent logic: EGX Winning Scanner, volume-spike ("Significant_Up") signal.

Ported from the original `winning_scanner.py` (v6) with the v7 stop and sizing rules that replaced it
in October 2026:

Signal (all on the CLOSED daily bar):
    volume >= 5x its prior-30-day average and the first day crossing 5x; volume >= 2x VolMA20;
    MACD(6,13,6) > signal; volume >= 10,000; close up >= 7 %.
Regime:   EGX70 EWI close > EMA20 and > EMA50, and EGX30 20-day return > 0.
Momentum: close > EMA50 and 20-day return > 0.  Liquidity: 20-day traded value >= EGP 1 m.
No chase: skip limit-up closes (>= +19.5 %).
Trade:    buy near the signal-day close; stop = max(entry x 0.92, entry - 1.25 x ATR14);
          once the high is >= +30 % the stop trails 12 % below the highest high; sell at the
          close of session 10 if not stopped.  3 positions x 33 %.

Everything here is causal: a row's values depend only on that bar and earlier bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

V7_PARAMS = {
    "relvol_min": 5.0, "close_min": 7.0, "vol_vs_ma": 2.0, "min_volume": 10_000, "mom_ret20": 0.0,
    "min_turnover": 1_000_000, "limit_up": 19.5, "atr_mult": 1.25, "max_stop_pct": 8.0,
    "trail_trigger_pct": 30.0, "trail_pct": 12.0, "hold_days": 10,
}


def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False).mean()


def atr(d: pd.DataFrame, n: int = 14) -> pd.Series:
    c = d["close"]
    tr = pd.concat([d["high"] - d["low"], (d["high"] - c.shift()).abs(),
                    (d["low"] - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=5).mean()


def add_v7_indicators(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_index().copy()
    c, v = d["close"], d["volume"]
    d["ret"] = c.pct_change() * 100
    d["MACD"] = ema(c, 6) - ema(c, 13)
    d["MACD_Signal"] = ema(d["MACD"], 6)
    d["EMA50"] = ema(c, 50)
    d["VolMA20"] = v.rolling(20, min_periods=1).mean()
    d["RelVol"] = v / v.shift(1).rolling(30, min_periods=5).mean()
    d["Ret20"] = (c / c.shift(20) - 1) * 100
    d["TurnMA20"] = (c * v).shift(1).rolling(20, min_periods=5).mean()
    d["ATR14"] = atr(d)
    return d


def egx_regime(egx30: pd.DataFrame | None, egx70ewi: pd.DataFrame | None) -> pd.Series:
    """Daily market switch. Missing index data means the switch is OFF (never assume ON)."""
    if egx30 is None or egx70ewi is None or egx30.empty or egx70ewi.empty:
        return pd.Series(dtype=bool)
    b, m = egx70ewi["close"], egx30["close"]
    on = (b > ema(b, 20)) & (b > ema(b, 50))
    ret20 = (m / m.shift(20) - 1) * 100
    out = pd.concat([on.rename("b"), (ret20 > 0).rename("m")], axis=1).ffill()
    return (out["b"].fillna(False).astype(bool) & out["m"].fillna(False).astype(bool))


def v7_stop(entry: float, atr14: float, p: dict = V7_PARAMS) -> float:
    if not np.isfinite(atr14):
        return entry * (1 - p["max_stop_pct"] / 100)
    return max(entry * (1 - p["max_stop_pct"] / 100), entry - p["atr_mult"] * atr14)


def v7_signals(daily: dict[str, pd.DataFrame], regime: pd.Series, p: dict = V7_PARAMS,
               require_regime: bool = True) -> pd.DataFrame:
    """All historical v7 entry signals (one row per symbol-day that passes every check)."""
    rows = []
    for sym, df in daily.items():
        if len(df) < 60:
            continue
        d = add_v7_indicators(df)
        first = (d["RelVol"] >= p["relvol_min"]) & (d["RelVol"].shift(1) < p["relvol_min"])
        sig = ((d["MACD"] > d["MACD_Signal"]) & first & (d["volume"] >= p["vol_vs_ma"] * d["VolMA20"])
               & (d["ret"] >= p["close_min"]) & (d["volume"] >= p["min_volume"])
               & (d["close"] > d["EMA50"]) & (d["Ret20"] > p["mom_ret20"])
               & (d["TurnMA20"] >= p["min_turnover"]) & (d["ret"] < p["limit_up"])).fillna(False)
        if require_regime:
            reg = regime.reindex(d.index, method="ffill").fillna(False).astype(bool) \
                if len(regime) else pd.Series(False, index=d.index)
            sig &= reg
        for dt in d.index[sig.values]:
            r = d.loc[dt]
            rows.append({"date": dt, "symbol": sym, "strategy": "EGX-V7", "agent": "technical",
                             "entry_type": "close", "entry_ref": float(r["close"]),
                             "stop": float(v7_stop(r["close"], r["ATR14"], p)),
                             "score": float(r["ret"]), "turnover20": float(r["TurnMA20"]),
                             "detail": f"close +{r['ret']:.1f}%, RelVol {r['RelVol']:.1f}x"})
    return pd.DataFrame(rows)
