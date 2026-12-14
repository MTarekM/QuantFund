"""Command line for the agentic fund.

    python -m quantfund.fund.cli fetch    --market egx --out data/egx
    python -m quantfund.fund.cli backtest --egx data/egx --indices data/indices --us data/us \
                                          --out reports/fund_backtest.md
    python -m quantfund.fund.cli scan     --egx data/egx --indices data/indices \
                                          --fundamentals Strategies.xlsx --held COMI,ETEL --capital 150000

Signal-only: no command places, changes or cancels an order or signs in to a broker.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .agents import FundCoordinator
from .backtest import BookConfig, simulate
from .data import fetch_tradingview, load_csv_dir, load_universe
from .fundamental import load_fundamentals, rank_fundamentals
from .report import (
    buy_and_hold,
    metrics,
    snapshot_forward_test,
    table,
    walk_forward_select,
    window,
)
from .strategy_rules import bb8_signals, rsi2_signals
from .technical import V7_PARAMS, egx_regime, v7_signals

RULE_FREEZE = pd.Timestamp("2026-10-16")  # the rules were tuned on data up to about here
COLS = ["total_return_pct", "cagr_pct", "max_drawdown_pct", "sharpe", "trades", "win_rate_pct",
        "profit_factor", "orders_per_month_avg"]
INDEX_SYMBOLS = {"EGX30": "EGX", "EGX70EWI": "EGX", "SPY": "AMEX"}


def _indices(folder):
    d = load_csv_dir(folder) if folder and Path(folder).exists() else {}
    return d.get("EGX30"), d.get("EGX70EWI"), d.get("SPY")


def cmd_fetch(a):
    if a.market == "indices":
        syms = [f"{x}:{k}" for k, x in INDEX_SYMBOLS.items()]
        failed = fetch_tradingview(syms, "EGX", a.out, a.bars)
    else:
        failed = fetch_tradingview(load_universe(a.market), "EGX" if a.market == "egx" else "NASDAQ",
                                   a.out, a.bars)
    print(f"fetched into {a.out}; {len(failed)} failed: {' '.join(failed[:40])}")


def _run_book(name, daily, sigs, costs, bench, start=None, end=None):
    rows, results = {}, {}
    for bps in costs:
        cfg = BookConfig(name=name, cost_bps=bps, start=start, end=end)
        r = simulate(daily, sigs, cfg)
        results[bps] = r
        m = metrics(r.equity, r.trades, r.orders_per_month)
        rows[f"{name} @ {bps:g} bps/side"] = m
    base = results[costs[0]]
    bh = buy_and_hold(bench, base.equity.index)
    return rows, results, bh


def _segments(res, bench):
    rows = {}
    eq, tr = res.equity, res.trades
    if eq.empty:
        return rows
    years = sorted(set(eq.index.year))
    spans = [(str(y), f"{y}-01-01", f"{y}-12-31") for y in years]
    spans += [("before rule freeze", None, RULE_FREEZE), ("after rule freeze (unseen)",
                                                          RULE_FREEZE + pd.Timedelta(days=1), None)]
    for label, s, e in spans:
        e2, t2 = window(eq, tr, s, e)
        if len(e2) < 5:
            continue
        rows[label] = metrics(e2, t2)
        bh = buy_and_hold(bench, e2.index)
        if bh is not None and len(bh) > 1:
            rows[label]["buy_hold_pct"] = 100 * (bh.iloc[-1] - 1)
    return rows


def _ml_section(daily, v7):
    """Walk-forward test of the ML entry filter on v7 signals (trained on closed trades only)."""
    try:
        from sklearn.metrics import roc_auc_score

        from .ml_filter import labelled_signals, walk_forward_gate
    except ImportError:
        return "\n### ML entry filter\n\nSkipped: scikit-learn is not installed.\n"
    g = walk_forward_gate(labelled_signals(daily, v7))
    scored = g[g["p_win"].notna() & g["trade_ret"].notna()]
    txt = [("\n### ML entry filter on v7 signals (walk-forward, quarterly retrain, "
            "trained only on trades closed before each quarter)\n")]
    if len(scored) < 30 or scored["trade_ret"].gt(0).nunique() < 2:
        return "\n".join([*txt, "Too few scored signals to judge.\n"])
    auc = roc_auc_score(scored["trade_ret"] > 0, scored["p_win"])
    rows = {}
    for name, part in (("kept (p_win >= 0.5)", scored[scored["keep"]]),
                       ("dropped (p_win < 0.5)", scored[~scored["keep"]]), ("all scored", scored)):
        r = part["trade_ret"]
        rows[name] = {"signals": len(r), "avg_trade_pct": 100 * r.mean() if len(r) else None,
                      "win_rate_pct": 100 * r.gt(0).mean() if len(r) else None}
    txt.append(f"Out-of-sample AUC {auc:.3f} on {len(scored)} signals from "
               f"{pd.Timestamp(scored['date'].min()).date()}. Single trades taken alone, 25 bps/side.\n")
    txt.append(table(rows, ["signals", "avg_trade_pct", "win_rate_pct"]))
    start = pd.Timestamp(scored["date"].min())
    kept = g[g["keep"]][v7.columns]
    book = {}
    for name, sigs in (("v7 alone", v7), ("v7 + ML gate", kept)):
        r = simulate(daily, sigs, BookConfig(cost_bps=25.0, start=start))
        book[f"{name} from {start.date()}"] = metrics(r.equity, r.trades)
    txt.append("\nSame period, 3-position book, 25 bps/side:\n")
    txt.append(table(book, COLS[:7]))
    return "\n".join(txt)


def cmd_backtest(a):
    egx30, egx70, spy = _indices(a.indices)
    costs_egx, costs_us = [25.0, 50.0, 75.0], [10.0, 25.0, 50.0]
    out = ["# Agentic fund backtest\n",
           ("Signal research only. Rules are fixed in code (no fitting in this run). "
            f"They were designed on data up to about {RULE_FREEZE.date()}, so only later bars "
            "are truly out of sample. Universes are today's symbol lists (survivorship bias). "
            "Fundamentals are not used here (no point-in-time history).\n")]
    summary = {}
    if a.egx:
        daily = load_csv_dir(a.egx)
        regime = egx_regime(egx30, egx70)
        out.append(f"\n## EGX ({len(daily)} symbols with data; market switch data "
                   f"{'found' if len(regime) else 'MISSING, so no EGX entries'})\n")
        v7 = v7_signals(daily, regime)
        bb8 = bb8_signals(daily, regime)
        variants = {"v7": v7, "bb8": bb8, "v7+bb8": pd.concat([v7, bb8], ignore_index=True)}
        rows, base_curves = {}, {}
        for vname, sigs in variants.items():
            r, res, bh = _run_book(f"EGX {vname}", daily, sigs, costs_egx, egx30)
            rows.update(r)
            base_curves[vname] = res[costs_egx[0]].equity
            if vname == "v7+bb8":
                combined = res[costs_egx[0]]
        if bh is not None and len(bh) > 1:
            rows["EGX30 buy and hold"] = metrics(bh * 100_000)
        out.append(table(rows, COLS))
        out.append("\n### Combined book (v7 first, then BB-8) by period, 25 bps/side\n")
        out.append(table(_segments(combined, egx30), COLS[:7] + ["buy_hold_pct"]))
        wf, picks = walk_forward_select(base_curves)
        if len(wf):
            out.append("\n### Walk-forward pick of the best recent variant (past 4 quarters only)\n")
            out.append(table({"walk-forward selector": metrics(wf * 100_000)}, COLS[:4]))
            out.append("\nPicks: " + ", ".join(f"{q} {p}" for q, p in picks) + "\n")
        grid = {}
        for rv in (4.0, 5.0, 6.0):
            for cm in (6.0, 7.0, 8.0):
                p = {**V7_PARAMS, "relvol_min": rv, "close_min": cm}
                res = simulate(daily, v7_signals(daily, regime, p), BookConfig(cost_bps=25.0))
                grid[f"RelVol {rv:g}x, close +{cm:g}%"] = metrics(res.equity, res.trades)
        out.append("\n### v7 robustness: neighbouring thresholds (25 bps/side)\n")
        out.append(table(grid, COLS[:7]))
        out.append(_ml_section(daily, v7))
        summary["egx"] = rows
    if a.us:
        daily = load_csv_dir(a.us)
        daily.pop("SPY", None)
        sigs = rsi2_signals(daily)
        rows, res, bh = _run_book("US RSI2", daily, sigs, costs_us, spy)
        if bh is not None and len(bh) > 1:
            rows["SPY buy and hold"] = metrics(bh * 100_000)
        out.append(f"\n## US ({len(daily)} symbols with data)\n")
        out.append(table(rows, COLS))
        out.append("\n### RSI(2) by period, 10 bps/side\n")
        out.append(table(_segments(res[costs_us[0]], spy), COLS[:7] + ["buy_hold_pct"]))
        summary["us"] = rows
    text = "\n".join(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    Path(a.out).with_suffix(".json").write_text(json.dumps(summary, default=str, indent=1))
    print(text)


def _positions(path):
    """Held positions CSV: symbol, strategy, entry_date, entry_price[, shares, stop]."""
    if not path:
        return []
    df = pd.read_csv(path)
    df["symbol"] = df["symbol"].astype(str).str.upper().str.replace(".CA", "", regex=False)
    return df.to_dict("records")


def cmd_scan(a):
    egx30, egx70, _ = _indices(a.indices)
    ctx = {"egx_daily": load_csv_dir(a.egx) if a.egx else {},
           "us_daily": load_csv_dir(a.us) if a.us else {}, "egx30": egx30, "egx70ewi": egx70,
           "fundamentals": load_fundamentals(a.fundamentals) if a.fundamentals else None,
           "positions": _positions(a.positions),
           "held": [s for s in (a.held or "").split(",") if s], "capital": a.capital,
           "cash": a.cash, "equity": a.equity, "equity_peak": a.equity_peak,
           "orders_used_this_month": a.orders_used}
    if a.asof:
        ctx["asof"] = pd.Timestamp(a.asof)
    out = FundCoordinator().run(ctx)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(out["result"]["report"])
        print(out["result"]["report"])
    else:
        print(json.dumps(out, default=str, indent=1))


def cmd_fundtest(a):
    egx30, _, _ = _indices(a.indices)
    ranked = rank_fundamentals(load_fundamentals(a.snapshot))
    res = snapshot_forward_test(load_csv_dir(a.egx), ranked, a.asof, a.end, egx30, a.cost_bps)
    text = (f"# Fundamental ranking dated {a.asof}: forward returns\n\nRanking source: "
            f"{ranked['source'].iloc[0]}. Bought at the next open, {a.cost_bps:g} bps per side.\n\n"
            + table(res, ["stocks", "avg_return_pct", "median_return_pct", "pct_up"]))
    print(text)


def cmd_prices(a):
    """Print each symbol's first open after --after and its last close (for offline forward tests)."""
    for folder in a.dirs:
        for sym, d in sorted(load_csv_dir(folder).items()):
            after = d.loc[d.index > pd.Timestamp(a.after)]
            if len(after):
                print(f"PX,{sym},{after.index[0].date()},{after['open'].iloc[0]:.4f},"
                      f"{after.index[-1].date()},{after['close'].iloc[-1]:.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="quantfund.fund")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--market", choices=["egx", "us", "indices"], required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--bars", type=int, default=1500)
    b = sub.add_parser("backtest")
    b.add_argument("--egx")
    b.add_argument("--us")
    b.add_argument("--indices")
    b.add_argument("--out", default="reports/fund_backtest.md")
    s = sub.add_parser("scan")
    s.add_argument("--egx")
    s.add_argument("--us")
    s.add_argument("--indices")
    s.add_argument("--fundamentals")
    s.add_argument("--held", default="")
    s.add_argument("--capital", type=float, default=0.0)
    s.add_argument("--orders-used", type=int, default=0)
    s.add_argument("--asof")
    s.add_argument("--positions", help="CSV of held positions for the exit agent")
    s.add_argument("--cash", type=float)
    s.add_argument("--equity", type=float, help="account value now, for the drawdown guard")
    s.add_argument("--equity-peak", type=float, help="highest account value so far")
    s.add_argument("--report", help="write the daily markdown plan here")
    t = sub.add_parser("fundtest", help="forward test of one dated fundamental ranking")
    t.add_argument("--egx", required=True)
    t.add_argument("--snapshot", required=True)
    t.add_argument("--asof", required=True)
    t.add_argument("--end")
    t.add_argument("--indices")
    t.add_argument("--cost-bps", type=float, default=25.0)
    pr = sub.add_parser("prices", help="first open after a date and last close, per symbol")
    pr.add_argument("dirs", nargs="+")
    pr.add_argument("--after", required=True)
    a = ap.parse_args(argv)
    {"fetch": cmd_fetch, "backtest": cmd_backtest, "scan": cmd_scan, "fundtest": cmd_fundtest,
     "prices": cmd_prices}[a.cmd](a)


if __name__ == "__main__":
    main()
