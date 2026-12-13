"""Strategy scanner agent logic: the rule sets from the original scanner beyond the v7 volume spike.

BB-8 (EGX consolidation breakout, Oct 2026):
    Minervini trend template; top 20 % relative strength over 3-12 months; 20-day range <= 30 %
    and last 10 days within 12 %; 20-day traded value >= EGP 5 m; EGX market switch ON.
    Entry: buy-stop at the 20-day high (pivot), skipped if the stock opens > 3 % above it.
    Stop: the higher of pivot x 0.93 and just under the 10-day low; never moved down.
    Exit: stop; on session 5 sell at the close if below entry; after that the first close
    below EMA10.  (The scanner's pyramiding adds at +2.5 % / +5 % are NOT modelled here.)

US-RSI2 (Connors RSI(2), Oct 2026):
    NASDAQ/NYSE stock >= $5 with >= $20 m average daily traded value; close > SMA200;
    RSI(2) <= 2; average daily range >= 3 %; most volatile first.
    Entry at the close.  Exit at the close on the first close above SMA5, or after 10 sessions.
    No stop (a 15 % stop made it worse in the original tests).

Martin Luk (US-LUK) and Qullamaggie (US-QM) need 30-minute bars for the first-30-minute-high
entry and the day-low stop, so they are not ported: daily bars would overstate them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .technical import ema

BB8_PARAMS = {"range20_max": 0.30, "range10_max": 0.12, "min_turnover": 5_000_000, "rs_pct_min": 80.0,
                  "pivot_stop": 0.07, "low_buffer": 0.005, "max_gap": 0.03, "check_session": 5, "ema_exit": 10}
RSI2_PARAMS = {"min_price": 5.0, "min_dollar_vol": 20_000_000, "rsi_max": 2.0, "adr_min": 3.0,
                   "sma_trend": 200, "sma_exit": 5, "max_hold": 10}


def sma(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=n).mean()


def rsi(close: pd.Series, n: int) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(down != 0, 100.0)


def relative_strength_score(close: pd.Series) -> pd.Series:
    """IBD-style weighted 3/6/9/12-month return (higher = stronger)."""
    r = lambda n: close / close.shift(n) - 1
    return 0.4 * r(63) + 0.2 * r(126) + 0.2 * r(189) + 0.2 * r(252)


def trend_template(d: pd.DataFrame) -> pd.Series:
    c = d["close"]
    s50, s150, s200 = sma(c, 50), sma(c, 150), sma(c, 200)
    lo52, hi52 = d["low"].rolling(252, min_periods=200).min(), d["high"].rolling(252, min_periods=200).max()
    return ((c > s150) & (c > s200) & (s150 > s200) & (s200 > s200.shift(21)) & (s50 > s150)
            & (s50 > s200) & (c > s50) & (c >= 1.3 * lo52) & (c >= 0.75 * hi52)).fillna(False)


def bb8_signals(daily: dict[str, pd.DataFrame], regime: pd.Series, p: dict = BB8_PARAMS) -> pd.DataFrame:
    """Setups armed at the close of `date`; the buy-stop is live on the NEXT session only."""
    rs = pd.DataFrame({s: relative_strength_score(df["close"]) for s, df in daily.items() if len(df) > 260})
    if rs.empty:
        return pd.DataFrame()
    rs_pct = rs.rank(axis=1, pct=True) * 100  # cross-sectional, same day only
    rows = []
    for sym in rs.columns:
        d = daily[sym].sort_index()
        c = d["close"]
        hi20, lo20 = d["high"].rolling(20).max(), d["low"].rolling(20).min()
        hi10, lo10 = d["high"].rolling(10).max(), d["low"].rolling(10).min()
        turn = (c * d["volume"]).rolling(20, min_periods=10).mean()
        reg = regime.reindex(d.index, method="ffill").fillna(False).astype(bool) \
            if len(regime) else pd.Series(False, index=d.index)
        ok = (trend_template(d) & (rs_pct[sym].reindex(d.index) >= p["rs_pct_min"])
              & (hi20 / lo20 - 1 <= p["range20_max"]) & (hi10 / lo10 - 1 <= p["range10_max"])
              & (turn >= p["min_turnover"]) & reg).fillna(False)
        for dt in d.index[ok.values]:
            pivot = float(hi20.loc[dt])
            stop = max(pivot * (1 - p["pivot_stop"]), float(lo10.loc[dt]) * (1 - p["low_buffer"]))
            rows.append({"date": dt, "symbol": sym, "strategy": "EGX-BB8", "agent": "strategy",
                             "entry_type": "buystop", "entry_ref": pivot, "stop": stop,
                             "score": float(rs_pct[sym].loc[dt]), "turnover20": float(turn.loc[dt]),
                             "detail": f"pivot {pivot:.3f}, RS pct {rs_pct[sym].loc[dt]:.0f}"})
    return pd.DataFrame(rows)


def rsi2_signals(daily: dict[str, pd.DataFrame], p: dict = RSI2_PARAMS) -> pd.DataFrame:
    rows = []
    for sym, df in daily.items():
        if len(df) < p["sma_trend"] + 5:
            continue
        d = df.sort_index()
        c = d["close"]
        dollar = (c * d["volume"]).rolling(20, min_periods=10).mean()
        adr = ((d["high"] / d["low"] - 1) * 100).rolling(20, min_periods=10).mean()
        r2 = rsi(c, 2)
        ok = ((c >= p["min_price"]) & (dollar >= p["min_dollar_vol"]) & (c > sma(c, p["sma_trend"]))
              & (r2 <= p["rsi_max"]) & (adr >= p["adr_min"])).fillna(False)
        for dt in d.index[ok.values]:
            rows.append({"date": dt, "symbol": sym, "strategy": "US-RSI2", "agent": "strategy",
                             "entry_type": "close", "entry_ref": float(c.loc[dt]), "stop": np.nan,
                             "score": float(adr.loc[dt]), "turnover20": float(dollar.loc[dt]),
                             "detail": f"RSI2 {r2.loc[dt]:.1f}, ADR {adr.loc[dt]:.1f}%"})
    return pd.DataFrame(rows)


def exit_indicators(d: pd.DataFrame) -> pd.DataFrame:
    """Series the simulator needs for rule-based exits (causal)."""
    c = d["close"]
    return pd.DataFrame({"ema10": ema(c, BB8_PARAMS["ema_exit"]), "sma5": sma(c, RSI2_PARAMS["sma_exit"])},
                        index=d.index)
