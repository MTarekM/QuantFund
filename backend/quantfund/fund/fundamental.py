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

# The 29 ranked strategies of the "Strategies" sheet, in its column order, with their groups.
# (strategy, group, metric column, higher_is_better)
STRATEGIES: list[tuple[str, str, str, bool]] = [
    ("Low P/E", "Value", "pe", False),
    ("P/E vs sector", "Value", "pe_rel_sector", False),
    ("Low P/B", "Value", "pb", False),
    ("Low P/S", "Value", "ps", False),
    ("Low EV/EBITDA", "Value", "ev_ebitda", False),
    ("Acquirer's Multiple", "Value", "acqm", False),
    ("High dividend yield", "Value", "dy", True),
    ("High FCF yield (proxy)", "Value", "fcf_yield", True),
    ("Graham number upside", "Value", "graham_upside", True),
    ("Low PEG", "GARP", "peg", False),
    ("Low PEGY", "GARP", "pegy", False),
    ("High ROAE", "Quality", "roae", True),
    ("High ROIC", "Quality", "roic", True),
    ("Gross profitability", "Quality", "gp_assets", True),
    ("High gross margin", "Quality", "gross_margin", True),
    ("High net margin", "Quality", "net_margin", True),
    ("Low asset growth", "Quality", "asset_growth", False),
    ("Piotroski F-score", "Strength", "piotroski", True),
    ("Low net debt/EBITDA", "Strength", "nd_ebitda", False),
    ("High interest cover", "Strength", "interest_cover", True),
    ("High current ratio", "Strength", "current_ratio", True),
    ("EPS growth", "Growth", "eps_growth", True),
    ("Revenue growth", "Growth", "revenue_growth", True),
    ("EBITDA growth", "Growth", "ebitda_growth", True),
    ("Last-qtr profit change", "Growth", "ni_qoq", True),
    ("Quarterly revenue momentum", "Growth", "rev_qoq", True),
    ("Magic Formula", "Classic", "magic_rank", False),
    ("Graham defensive score", "Classic", "graham_def", True),
    ("Buffett quality score", "Classic", "buffett", True),
]
assert len(STRATEGIES) == 29

# Headers of the "Strategies" sheet (snake-cased, underscores removed) -> internal names.
HEADER_MAP = {
    "ticker": "ticker", "stock": "name", "sector": "sector", "investable": "investable",
    "closeprice": "price", "marketcap": "market_cap", "basicsharesouts": "shares",
    "eps": "eps_ttm", "bvps": "bvps", "qend": "revenue_q", "qstart": "revenue_q_prev",
    "revenuettm": "revenue_ttm", "grossprofitttm": "gross_profit_ttm", "ebitda": "ebitda_ttm",
    "ebitttm": "ebit_ttm", "netincome": "net_income_ttm", "capexttm": "capex_ttm",
    "totalassets": "total_assets", "totalequity": "total_equity", "totaldebt": "total_debt",
    "cash": "cash", "grossprofitmargin": "gross_margin", "roae": "roae",
    "currentratio": "current_ratio", "interestcover": "interest_cover",
    "epsgrowth": "eps_growth", "revenuegrowth": "revenue_growth", "ebitdagrowth": "ebitda_growth",
    "assetgrowth": "asset_growth", "changelastqtrprofityoy": "ni_qoq", "dy": "dy",
    "f1": "f1", "f2": "f2", "f3": "f3", "f4": "f4", "f5": "f5", "f6": "f6", "f7": "f7",
    "totalrank": "sheet_total_rank", "investablerank": "sheet_rank",
    "totalstrategy": "sheet_label", "totalscore": "sheet_total_score",
}


def _snake(s: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(s).strip().lower()).strip("_")


def _num(x):
    """Parse sheet text such as '1,234.5', '42.1%', '6.42x', '(13.4%)' into a number."""
    if isinstance(x, (int, float, np.number)) or x is None:
        return x
    t = str(x).strip().replace(",", "")
    if not t:
        return np.nan
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()")
    pct = t.endswith("%")
    t = t.rstrip("%x")
    try:
        v = float(t)
    except ValueError:
        return np.nan
    v = v / 100 if pct else v
    return -v if neg else v


TEXT_COLS = {"ticker", "name", "sector", "investable", "sheet_label"}


def load_fundamentals(path: str, sheet: str | int = "Strategies") -> pd.DataFrame:
    """Read the "Strategies" sheet (xlsx) or a CSV export of it."""
    if str(path).lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, sheet_name=sheet)
    else:
        df = pd.read_csv(path)
    df = df.rename(columns={c: HEADER_MAP.get(_snake(c).replace("_", ""), _snake(c))
                            for c in df.columns})
    df = df.loc[:, ~df.columns.duplicated()]
    df = df[df.get("ticker").notna()] if "ticker" in df else df
    for c in df.columns:
        if c not in TEXT_COLS:
            df[c] = df[c].map(_num)
    if "ticker" in df:
        df["ticker"] = df["ticker"].astype(str).str.replace(r"\.CA$", "", regex=True).str.upper()
    return df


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
    # FCF proxy as in the sheet: (EBITDA - capex) / market cap; operating cash flow if given
    fcf = (g("ocf_ttm") if "ocf_ttm" in f else ebitda) - g("capex_ttm").abs()
    f["fcf_yield"] = _div(fcf, mcap)
    f["dy"] = g("dy") if "dy" in f else _div(g("dividend_ps"), price)
    graham = np.sqrt((22.5 * eps * bvps).where(lambda x: x > 0))
    f["graham_upside"] = _div(graham, price) - 1
    growth_pct = g("eps_growth") * 100
    f["peg"] = _div(pe, growth_pct.where(growth_pct > 0))
    f["pegy"] = _div(pe, (growth_pct + f["dy"].fillna(0) * 100).where(lambda x: x > 0))
    invested = (equity + debt.fillna(0) - cash.fillna(0)).where(lambda x: x > 0)
    f["roic"] = _div(ebit, invested).clip(-1, 1)
    f["net_margin"] = _div(ni, rev)
    f["gp_assets"] = _div(gp, assets)
    f["nd_ebitda"] = _div(debt.fillna(0) - cash.fillna(0), ebitda.where(ebitda > 0))
    cr = g("current_ratio") if "current_ratio" in f else _div(g("current_assets"),
                                                                g("current_liabilities"))
    f["current_ratio"] = cr
    f["roae"] = g("roae") if "roae" in f else _div(ni, equity.where(equity > 0))
    f["gross_margin"] = g("gross_margin") if "gross_margin" in f else _div(gp, rev)
    f["interest_cover"] = g("interest_cover")
    f["revenue_growth"] = g("revenue_growth")
    f["ebitda_growth"] = g("ebitda_growth")
    f["de"] = _div(debt, equity.where(equity > 0))
    f["eps_growth"] = g("eps_growth")
    f["rev_qoq"] = _div(g("revenue_q"), g("revenue_q_prev")) - 1
    if "ni_qoq" not in f:
        f["ni_qoq"] = _div(g("net_income_q") - g("net_income_q_prev"),
                           g("net_income_q_prev").abs())
    if "asset_growth" not in f:
        f["asset_growth"] = _div(assets, g("total_assets_prev")) - 1

    roa = _div(ni, assets)
    gm = _div(gp, rev)
    at = _div(rev, assets)
    tests = [roa > 0, g("ocf_ttm") > 0, roa > g("roa_prev"), f["de"] < g("de_prev"),
             cr > g("current_ratio_prev"), shares <= g("shares_prev"),
             (gm > g("gross_margin_prev")) | (at > g("asset_turnover_prev"))]
    fcols = [f"f{i}" for i in range(1, 8)]
    if all(c in f for c in fcols):
        f["piotroski"] = f[fcols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
    else:
        f["piotroski"] = sum(t.astype(float) for t in tests)
    gd = [mcap > mcap.median(), cr >= 2, f["de"] < 1, eps > 0, f["dy"] > 0,
          g("eps_growth") > 0, (pe * f["pb"]) <= 22.5]
    f["graham_def"] = sum(t.astype(float) for t in gd)
    bq = [f["roic"] > 0.15, f["net_margin"] > 0.10, f["de"] < 0.5, g("eps_growth") > 0, fcf > 0]
    f["buffett"] = sum(t.astype(float) for t in bq)
    f["magic_rank"] = f["roic"].rank(ascending=False) + f["ey"].rank(ascending=False)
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
    out["source"] = "port"
    if "sheet_label" in f and f["sheet_label"].notna().any():
        # The sheet's own live-formula result is the reference: keep it, and keep the port's
        # rank beside it so any drift between the two is visible.
        out["port_rank"], out["port_label"] = out["rank"], out["label"]
        out["rank"] = _col(f, "sheet_rank")
        out["label"] = f["sheet_label"].astype(str)
        out["total_score"] = _col(f, "sheet_total_score").fillna(out["total_score"])
        out["source"] = "sheet"
    return out.sort_values("rank", na_position="last").reset_index(drop=True)
