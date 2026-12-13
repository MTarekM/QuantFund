"""Fundamental scanner agent logic: a pandas port of the original 29-strategy Excel ranker (strategies.py).

Each strategy ranks the investable stocks on one metric (1 = best).  A rank becomes a percentile
100 x (1 - (rank - 1) / max(1, n - 1)); a group score is the mean percentile of its strategies;
the total is the weighted mean of the available groups (needs >= 3 groups; Value weight 1,
GARP 0.5, the rest 1).  Labels: Buy = top 15, Watch = top 40, otherwise DontBuy.

Why this agent is NOT in the backtest: there is no point-in-time history of these statements,
so ranking past trades with today's fundamentals would leak the future.  It ranks live only.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

SETTINGS = {"pe_cap": 60.0, "fund_pe": 10.0, "buy_top": 15, "watch_top": 40, "min_groups": 3}
GROUP_WEIGHTS = {"Value": 1.0, "GARP": 0.5, "Quality": 1.0, "Strength": 1.0, "Growth": 1.0,
                 "Classic": 1.0}

# (strategy, group, metric column, higher_is_better)
STRATEGIES: list[tuple[str, str, str, bool]] = [
    ("Low P/E", "Value", "pe", False),
    ("Low P/E vs sector", "Value", "pe_rel_sector", False),
    ("Low P/B", "Value", "pb", False),
    ("Low P/S", "Value", "ps", False),
    ("Low EV/EBITDA", "Value", "ev_ebitda", False),
    ("Acquirer's multiple", "Value", "acqm", False),
    ("Earnings yield", "Value", "ey", True),
    ("FCF yield", "Value", "fcf_yield", True),
    ("Dividend yield", "Value", "dy", True),
    ("Graham number upside", "Value", "graham_upside", True),
    ("Low PEG", "GARP", "peg", False),
    ("Low PEGY", "GARP", "pegy", False),
    ("GARP P/E below 10 with growth", "GARP", "garp_flag", True),
    ("ROIC", "Quality", "roic", True),
    ("Net margin", "Quality", "net_margin", True),
    ("Gross profit / assets", "Quality", "gp_assets", True),
    ("Buffett quality score", "Quality", "buffett", True),
    ("Piotroski F (7)", "Quality", "piotroski", True),
    ("Low net debt / EBITDA", "Strength", "nd_ebitda", False),
    ("Current ratio", "Strength", "current_ratio", True),
    ("Low debt / equity", "Strength", "de", False),
    ("Graham defensive score", "Strength", "graham_def", True),
    ("EPS growth", "Growth", "eps_growth", True),
    ("Revenue growth QoQ", "Growth", "rev_qoq", True),
    ("Earnings growth QoQ", "Growth", "ni_qoq", True),
    ("Low asset growth", "Growth", "asset_growth", False),
    ("Magic formula", "Classic", "magic_rank", False),
    ("Fundamental P/E flag", "Classic", "fundpe_flag", True),
    ("P/E below sector flag", "Classic", "pe_sector_flag", True),
]
assert len(STRATEGIES) == 29

# Headers in the "Strategies" sheet -> internal names.  Unknown columns are kept, snake-cased.
HEADER_MAP = {
    "ticker": "ticker", "stock": "name", "sector": "sector", "investable": "investable",
    "closeprice": "price", "close": "price", "marketcap": "market_cap",
    "basicsharesouts": "shares", "eps": "eps_ttm", "bvps": "bvps",
    "revenue_ttm": "revenue_ttm", "revenuettm": "revenue_ttm", "netincome_ttm": "net_income_ttm",
    "grossprofit_ttm": "gross_profit_ttm", "ebitda_ttm": "ebitda_ttm", "ebit_ttm": "ebit_ttm",
    "totaldebt": "total_debt", "cash": "cash", "totalassets": "total_assets",
    "totalequity": "total_equity", "currentassets": "current_assets",
    "currentliabilities": "current_liabilities", "ocf_ttm": "ocf_ttm", "capex_ttm": "capex_ttm",
    "dps": "dividend_ps", "epsgrowth": "eps_growth",
}


def _snake(s: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(s).strip().lower()).strip("_")


def load_fundamentals(path: str) -> pd.DataFrame:
    df = pd.read_excel(path) if str(path).lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    cols = {}
    for c in df.columns:
        key = _snake(c)
        cols[c] = HEADER_MAP.get(key.replace("_", ""), HEADER_MAP.get(key, key))
    return df.rename(columns=cols)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(df[name], errors="coerce") if name in df else pd.Series(np.nan, index=df.index)


def _div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.where(b != 0)


def compute_metrics(df: pd.DataFrame, s: dict = SETTINGS) -> pd.DataFrame:
    f = df.copy()
    g = lambda n: _col(f, n)
    price, shares = g("price"), g("shares")
    mcap = g("market_cap").fillna(price * shares)
    eps, bvps, ni = g("eps_ttm"), g("bvps"), g("net_income_ttm")
    ni = ni.fillna(eps * shares)
    rev, gp, ebitda, ebit = g("revenue_ttm"), g("gross_profit_ttm"), g("ebitda_ttm"), g("ebit_ttm")
    ebit = ebit.fillna(ebitda)
    debt, cash, assets, equity = g("total_debt"), g("cash"), g("total_assets"), g("total_equity")
    ev = mcap + debt.fillna(0) - cash.fillna(0)

    pe = _div(price, eps).where(lambda x: (x > 0) & (x <= s["pe_cap"]))
    f["pe"] = pe
    if "sector" in f:
        sector_pe = pe.groupby(f["sector"]).transform("median")
    else:
        sector_pe = pd.Series(pe.median(), index=f.index)
    f["pe_rel_sector"] = _div(pe, sector_pe)
    f["pb"] = _div(price, bvps).where(lambda x: x > 0)
    f["ps"] = _div(mcap, rev).where(lambda x: x > 0)
    f["ev_ebitda"] = _div(ev, ebitda).where(lambda x: x > 0)
    f["acqm"] = _div(ev, ebit).where(lambda x: x > 0)
    f["ey"] = _div(ebit, ev)
    fcf = g("ocf_ttm") - g("capex_ttm").abs()
    f["fcf_yield"] = _div(fcf, mcap)
    f["dy"] = _div(g("dividend_ps"), price)
    graham = np.sqrt((22.5 * eps * bvps).where(lambda x: x > 0))
    f["graham_upside"] = _div(graham, price) - 1
    growth_pct = g("eps_growth") * 100
    f["peg"] = _div(pe, growth_pct.where(growth_pct > 0))
    f["pegy"] = _div(pe, (growth_pct + f["dy"].fillna(0) * 100).where(lambda x: x > 0))
    f["garp_flag"] = ((pe <= s["fund_pe"]) & (growth_pct > 0)).astype(float).where(pe.notna())
    invested = (equity + debt.fillna(0) - cash.fillna(0)).where(lambda x: x > 0)
    f["roic"] = _div(ebit, invested).clip(-1, 1)
    f["net_margin"] = _div(ni, rev)
    f["gp_assets"] = _div(gp, assets)
    f["nd_ebitda"] = _div(debt.fillna(0) - cash.fillna(0), ebitda.where(ebitda > 0))
    cr = _div(g("current_assets"), g("current_liabilities"))
    f["current_ratio"] = cr
    f["de"] = _div(debt, equity.where(equity > 0))
    f["eps_growth"] = g("eps_growth")
    f["rev_qoq"] = _div(g("revenue_q"), g("revenue_q_prev")) - 1
    f["ni_qoq"] = _div(g("net_income_q") - g("net_income_q_prev"), g("net_income_q_prev").abs())
    f["asset_growth"] = _div(assets, g("total_assets_prev")) - 1

    roa = _div(ni, assets)
    gm = _div(gp, rev)
    at = _div(rev, assets)
    tests = [roa > 0, g("ocf_ttm") > 0, roa > g("roa_prev"), f["de"] < g("de_prev"),
             cr > g("current_ratio_prev"), shares <= g("shares_prev"),
             (gm > g("gross_margin_prev")) | (at > g("asset_turnover_prev"))]
    f["piotroski"] = sum(t.astype(float) for t in tests)
    gd = [mcap > mcap.median(), cr >= 2, f["de"] < 1, eps > 0, f["dy"] > 0,
          g("eps_growth") > 0, (pe * f["pb"]) <= 22.5]
    f["graham_def"] = sum(t.astype(float) for t in gd)
    bq = [f["roic"] > 0.15, f["net_margin"] > 0.10, f["de"] < 0.5, g("eps_growth") > 0, fcf > 0]
    f["buffett"] = sum(t.astype(float) for t in bq)
    f["magic_rank"] = f["roic"].rank(ascending=False) + f["ey"].rank(ascending=False)
    f["fundpe_flag"] = (pe <= s["fund_pe"]).astype(float).where(pe.notna())
    f["pe_sector_flag"] = (f["pe_rel_sector"] < 1).astype(float).where(pe.notna())
    return f


def rank_fundamentals(df: pd.DataFrame, s: dict = SETTINGS) -> pd.DataFrame:
    """Return one row per stock with group scores, total score, rank and Buy/Watch/DontBuy."""
    f = compute_metrics(df, s)
    inv = f["investable"].astype(str).str.lower().isin(["1", "true", "yes", "y"]) \
        if "investable" in f else pd.Series(True, index=f.index)
    pct = pd.DataFrame(index=f.index)
    for name, _group, col, higher in STRATEGIES:
        x = f[col].where(inv)
        r = x.rank(ascending=not higher, method="min")
        n = x.notna().sum()
        pct[name] = 100 * (1 - (r - 1) / max(1, n - 1))
    out = f[[c for c in ("ticker", "name", "sector", "price") if c in f]].copy()
    for group in GROUP_WEIGHTS:
        names = [n for n, g, _, _ in STRATEGIES if g == group]
        out[f"score_{group.lower()}"] = pct[names].mean(axis=1, skipna=True)
    gcols = [f"score_{g.lower()}" for g in GROUP_WEIGHTS]
    w = pd.Series({f"score_{g.lower()}": v for g, v in GROUP_WEIGHTS.items()})
    avail = out[gcols].notna()
    num = (out[gcols].fillna(0) * w).sum(axis=1)
    den = (avail * w).sum(axis=1)
    out["total_score"] = (num / den.where(den > 0)).where(avail.sum(axis=1) >= s["min_groups"])
    out.loc[~inv, "total_score"] = np.nan
    out["rank"] = out["total_score"].rank(ascending=False, method="min")
    out["label"] = np.select([out["rank"] <= s["buy_top"], out["rank"] <= s["watch_top"]],
                             ["Buy", "Watch"], "DontBuy")
    return out.sort_values("rank", na_position="last").reset_index(drop=True)
