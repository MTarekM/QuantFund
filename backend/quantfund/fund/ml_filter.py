"""ML entry-filter agent logic: score v7 signals with a gradient-boosting model, walk-forward only.

Follows the two-tier idea from the EGX signal-filter research (a structural gate, then a
HistGradientBoostingClassifier on momentum / pullback features).  The original 47K-row model
and its exact feature definitions are not in this repo, so this module rebuilds the filter from
price data alone and checks honestly whether it helps:

* Label: did the trade make money after costs under the v7 exits (stop, 30 % / 12 % trail,
  close of session 10), taken on its own without portfolio slots.
* Walk-forward: for each quarter, the model is trained only on signals whose trade had already
  CLOSED before that quarter began, so no outcome is used before it was known.
* Gate: keep a signal when the model's win probability >= `threshold` (fixed at 0.5, not tuned).
  Until `min_train` closed trades exist, every signal passes.

Needs scikit-learn (optional dependency `ml`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .technical import V7_PARAMS, add_v7_indicators

FEATURES = ["ret", "RelVol", "Ret20", "macd_diff_pct", "cci20", "rsi14", "dist_ema50_pct",
            "atr_pct", "since_cross_down", "retrace_pct", "turnover_log"]


def feature_frame(d: pd.DataFrame) -> pd.DataFrame:
    x = add_v7_indicators(d)
    c = x["close"]
    tp = (x["high"] + x["low"] + c) / 3
    md = tp.rolling(20).apply(lambda s: np.mean(np.abs(s - s.mean())), raw=True)
    x["cci20"] = (tp - tp.rolling(20).mean()) / (0.015 * md.replace(0, np.nan))
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    x["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    x["macd_diff_pct"] = 100 * (x["MACD"] - x["MACD_Signal"]) / c
    x["dist_ema50_pct"] = 100 * (c / x["EMA50"] - 1)
    x["atr_pct"] = 100 * x["ATR14"] / c
    below = (x["MACD"] < x["MACD_Signal"]).astype(int)
    cross_down = (below.diff() == 1)
    grp = cross_down.cumsum()
    x["since_cross_down"] = x.groupby(grp).cumcount().where(grp > 0)
    x["retrace_pct"] = 100 * (1 - c.shift(1) / x["high"].rolling(20).max().shift(1))
    x["turnover_log"] = np.log10(x["TurnMA20"].clip(lower=1))
    return x


def v7_outcome(d: pd.DataFrame, date, entry: float, stop: float, cost_bps: float = 25.0,
               p: dict = V7_PARAMS):
    """Exit of one v7 trade taken alone. Returns (exit_date, net_return) or (None, nan) if open."""
    cost = cost_bps / 10_000
    after = d.loc[d.index > date]
    hh = entry
    for k, (t, bar) in enumerate(after.iterrows(), start=1):
        if bar["open"] <= stop:
            px = bar["open"]
        elif bar["low"] <= stop:
            px = stop
        elif k >= p["hold_days"]:
            px = bar["close"]
        else:
            hh = max(hh, bar["high"])
            if hh >= entry * (1 + p["trail_trigger_pct"] / 100):
                stop = max(stop, hh * (1 - p["trail_pct"] / 100))
            continue
        return t, (px * (1 - cost)) / (entry * (1 + cost)) - 1
    return None, np.nan


def labelled_signals(daily: dict[str, pd.DataFrame], signals: pd.DataFrame) -> pd.DataFrame:
    if signals is None or signals.empty:
        return pd.DataFrame()
    rows = []
    feats = {}
    for r in signals.to_dict("records"):
        s = r["symbol"]
        if s not in feats:
            feats[s] = feature_frame(daily[s])
        f = feats[s].loc[r["date"], FEATURES].to_dict()
        exit_date, ret = v7_outcome(daily[s], r["date"], r["entry_ref"], r["stop"])
        rows.append({**r, **f, "exit_date": exit_date, "trade_ret": ret})
    return pd.DataFrame(rows)


def walk_forward_gate(lab: pd.DataFrame, threshold: float = 0.5, min_train: int = 150,
                      seed: int = 0) -> pd.DataFrame:
    """Add `p_win` and `keep` to each signal, using only trades closed before its quarter."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    lab = lab.sort_values("date").copy()
    lab["p_win"], lab["keep"] = np.nan, True
    q = pd.to_datetime(lab["date"]).dt.to_period("Q")
    for qq in sorted(q.unique()):
        start = qq.start_time
        train = lab[lab["exit_date"].notna() & (pd.to_datetime(lab["exit_date"]) < start)]
        if len(train) < min_train or train["trade_ret"].gt(0).nunique() < 2:
            continue
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                               l2_regularization=1.0, random_state=seed)
        model.fit(train[FEATURES], train["trade_ret"] > 0)
        m = q == qq
        p = model.predict_proba(lab.loc[m, FEATURES])[:, 1]
        lab.loc[m, "p_win"] = p
        lab.loc[m, "keep"] = p >= threshold
    return lab


def fit_live_model(lab: pd.DataFrame, seed: int = 0):
    """Model for today's scan: trained on every trade that has already closed."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    train = lab[lab["exit_date"].notna()]
    if len(train) < 150:
        return None
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                           l2_regularization=1.0, random_state=seed)
    return model.fit(train[FEATURES], train["trade_ret"] > 0)
