from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from quantfund.fund.agents import (
    MIX,
    AllocationAgent,
    ExitAgent,
    FundCoordinator,
    RiskAgent,
)
from quantfund.fund.backtest import BookConfig, simulate
from quantfund.fund.data import load_universe
from quantfund.fund.fundamental import STRATEGIES, rank_fundamentals
from quantfund.fund.report import metrics, walk_forward_select
from quantfund.fund.strategy_rules import bb8_signals, rsi2_signals
from quantfund.fund.technical import egx_regime, v7_signals

IDX = pd.bdate_range("2023-01-02", periods=420)


def _bars(seed, drift=0.0008, vol=0.02, spikes=True, price=100.0, base_vol=12.0):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, vol, len(IDX))
    if spikes:
        jump = rng.random(len(IDX)) < 0.02
        r[jump] += 0.09
    c = price * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.003, len(IDX)))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.008, len(IDX))))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.008, len(IDX))))
    v = rng.lognormal(base_vol, 0.3, len(IDX))
    if spikes:
        v[jump] *= 9
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v}, index=IDX)


def _universe(n=25):
    return {f"S{i}": _bars(i) for i in range(n)}


def _regime():
    idx = _bars(999, drift=0.002, vol=0.005, spikes=False)
    return egx_regime(idx, idx), idx


def _keys(df):
    return set(zip(df["date"], df["symbol"])) if len(df) else set()


def test_signals_are_causal():
    daily = _universe()
    regime, _ = _regime()
    cut = IDX[300]
    trunc = {s: d.loc[:cut] for s, d in daily.items()}
    for fn in (lambda d: v7_signals(d, regime), lambda d: bb8_signals(d, regime),
               lambda d: rsi2_signals(d)):
        full = fn(daily)
        part = fn(trunc)
        full_before = full[full["date"] <= cut] if len(full) else full
        assert _keys(full_before) == _keys(part)


def test_v7_finds_spikes_and_respects_regime():
    daily = _universe()
    regime, _ = _regime()
    sig = v7_signals(daily, regime)
    assert len(sig) > 0
    assert (sig["stop"] < sig["entry_ref"]).all()
    assert (sig["stop"] >= sig["entry_ref"] * 0.92 - 1e-9).all()
    off = pd.Series(False, index=IDX)
    assert v7_signals(daily, off).empty
    assert v7_signals(daily, pd.Series(dtype=bool)).empty  # missing index data = switch off


def _one_bar_frame(rows):
    return pd.DataFrame(rows, index=pd.bdate_range("2024-01-01", periods=len(rows)),
                        columns=["open", "high", "low", "close", "volume"])


def test_buystop_fills_next_day_and_skips_gaps():
    d = _one_bar_frame([[10, 10.2, 9.9, 10, 1e6], [10.1, 10.6, 10.0, 10.5, 1e6],
                        [10.5, 10.7, 10.4, 10.6, 1e6], [10.6, 10.7, 10.5, 10.6, 1e6]])
    sig = pd.DataFrame([{"date": d.index[0], "symbol": "A", "strategy": "EGX-BB8", "entry_type": "buystop",
                             "entry_ref": 10.3, "stop": 9.5, "score": 1.0, "turnover20": 1e9}])
    r = simulate({"A": d}, sig, BookConfig(cost_bps=0, dd_pause=-1, dd_half=-1))
    t = r.trades if len(r.trades) else None
    eq = r.equity
    assert eq.index[0] == d.index[0]
    # filled on day 2 at the pivot (open 10.1 below pivot), not on the signal day
    assert eq.iloc[0] == 100_000
    assert eq.iloc[1] != 100_000
    assert t is None or t.iloc[0]["entry"] == 10.3
    gap = _one_bar_frame([[10, 10.2, 9.9, 10, 1e6], [10.7, 10.9, 10.6, 10.8, 1e6]])
    r2 = simulate({"A": gap}, sig, BookConfig(cost_bps=0))
    assert r2.equity.iloc[-1] == 100_000  # opened > 3 % above pivot: no trade


def test_stop_gap_fills_at_open_and_costs_apply():
    d = _one_bar_frame([[10, 10.1, 9.9, 10, 1e6], [9.0, 9.2, 8.8, 9.1, 1e6]])
    sig = pd.DataFrame([{"date": d.index[0], "symbol": "A", "strategy": "EGX-V7", "entry_type": "close",
                             "entry_ref": 10.0, "stop": 9.5, "score": 1.0, "turnover20": 1e9}])
    r = simulate({"A": d}, sig, BookConfig(cost_bps=50))
    tr = r.trades.iloc[0]
    assert tr["reason"] == "stop_gap" and tr["exit"] == 9.0
    assert tr["ret_pct"] < -10.0  # -10 % move plus costs on both sides


def test_book_limits_hold():
    daily = _universe(30)
    regime, _ = _regime()
    sigs = pd.concat([v7_signals(daily, regime), bb8_signals(daily, regime)], ignore_index=True)
    r = simulate(daily, sigs, BookConfig())
    tr = r.trades
    assert len(tr) > 0
    events = sorted([(t, 1) for t in tr.entry_date] + [(t, -1) for t in tr.exit_date],
                    key=lambda x: (x[0], x[1]))
    open_n = peak = 0
    for _, k in events:
        open_n += k
        peak = max(peak, open_n)
    assert peak <= 3
    assert (r.equity > 0).all()


def test_fundamental_ranker_orders_cheap_quality_first():
    n = 60
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"ticker": [f"T{i}" for i in range(n)], "sector": ["A", "B"] * (n // 2),
                           "investable": ["Yes"] * n, "price": rng.uniform(5, 50, n),
                           "shares": 1e8, "eps_ttm": rng.uniform(0.2, 3, n), "bvps": rng.uniform(2, 20, n),
                           "revenue_ttm": rng.uniform(5e8, 5e9, n), "gross_profit_ttm": rng.uniform(1e8, 1e9, n),
                           "ebitda_ttm": rng.uniform(1e8, 8e8, n), "total_debt": rng.uniform(0, 1e9, n),
                           "cash": rng.uniform(0, 5e8, n), "total_assets": rng.uniform(2e9, 6e9, n),
                           "total_equity": rng.uniform(1e9, 3e9, n), "current_assets": 1e9,
                           "current_liabilities": rng.uniform(3e8, 1e9, n), "ocf_ttm": rng.uniform(-1e8, 6e8, n),
                           "capex_ttm": 1e8, "dividend_ps": rng.uniform(0, 1, n), "eps_growth": rng.uniform(-0.2, 0.5, n)})
    best = {"ticker": "GOOD", "sector": "A", "investable": "Yes", "price": 10.0, "shares": 1e8, "eps_ttm": 2.5,
                "bvps": 20.0, "revenue_ttm": 5e9, "gross_profit_ttm": 2e9, "ebitda_ttm": 1.5e9, "total_debt": 0.0,
                "cash": 1e9, "total_assets": 3e9, "total_equity": 2.5e9, "current_assets": 2e9,
                "current_liabilities": 3e8, "ocf_ttm": 1.2e9, "capex_ttm": 1e8, "dividend_ps": 1.0, "eps_growth": 0.6}
    worst = {"ticker": "BAD", "sector": "A", "investable": "Yes", "price": 60.0, "shares": 1e8, "eps_ttm": 0.1,
                 "bvps": 1.0, "revenue_ttm": 2e8, "gross_profit_ttm": 1e7, "ebitda_ttm": 1e7, "total_debt": 3e9,
                 "cash": 0.0, "total_assets": 6e9, "total_equity": 2e8, "current_assets": 2e8,
                 "current_liabilities": 1e9, "ocf_ttm": -2e8, "capex_ttm": 2e8, "dividend_ps": 0.0, "eps_growth": -0.5}
    out = rank_fundamentals(pd.concat([df, pd.DataFrame([best, worst])], ignore_index=True))
    assert len(STRATEGIES) == 29
    assert out.iloc[0]["ticker"] == "GOOD" and out.iloc[0]["label"] == "Buy"
    bad = out.set_index("ticker").loc["BAD"]
    assert bad["label"] == "DontBuy" and bad["rank"] >= n - 5
    assert (out["label"] == "Buy").sum() == 15


def test_agents_are_signal_only_and_respect_limits():
    cands = [{"symbol": f"X{i}", "strategy": "EGX-V7", "status": "active", "entry_ref": 10.0,
              "score": 5 - i, "turnover20": 1e9} for i in range(5)]

    def plan(**ctx):
        risk = RiskAgent().run(ctx)
        assert risk["execution_authority"] == "none"
        alloc = AllocationAgent().run({**ctx, "risk": risk["result"], "candidates": cands})
        return risk["result"], alloc["result"]["suggested_entries"]

    _, picks = plan(held=["H1"], capital=90_000)
    assert len(picks) == 2 and picks[0]["suggested_cash"] == 30_000  # 3 max minus 1 held
    assert plan(held=["A", "B", "C"])[1] == []
    assert plan(orders_used_this_month=49)[1] == []
    _, picks = plan(capital=90_000, equity=90, equity_peak=100)  # -10 %: half size
    assert picks[0]["suggested_cash"] == 15_000
    assert plan(capital=90_000, equity=80, equity_peak=100)[1] == []  # -20 %: paused
    watch = [{**c, "status": "watch"} for c in cands]
    r = RiskAgent().run({"capital": 90_000})["result"]
    assert AllocationAgent().run({"risk": r, "candidates": watch})["result"]["suggested_entries"] == []
    assert MIX["EGX-V7"] == "active"
    regime_idx = _bars(999, drift=0.002, vol=0.005, spikes=False)
    out = FundCoordinator().run({"egx_daily": _universe(10), "egx30": regime_idx,
                                 "egx70ewi": regime_idx, "capital": 100_000})
    assert out["execution_authority"] == "none"
    assert len(out["result"]["entries"]) <= 3 and "Signals only" in out["result"]["report"]
    assert "EGX30 20-session return" in out["result"]["report"]


def test_exit_agent_stops_trail_and_time_exit():
    idx = pd.bdate_range("2025-01-01", periods=40)
    close = pd.Series(np.r_[np.full(20, 10.0), np.linspace(10.2, 14.0, 20)], index=idx)
    d = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                      "volume": 1e6})
    pos = {"symbol": "AAA", "strategy": "EGX-V7", "entry_price": 10.0}
    fresh = ExitAgent().run({"egx_daily": {"AAA": d},
                             "positions": [{**pos, "entry_date": idx[-3]}]})
    p = fresh["result"]["positions"][0]
    assert fresh["execution_authority"] == "none" and p["action"] == "hold"
    assert p["trail_active"] and p["stop"] == pytest.approx(14.0 * 1.01 * 0.88, rel=1e-3)
    old = ExitAgent().run({"egx_daily": {"AAA": d},
                           "positions": [{**pos, "entry_date": idx[19]}]})["result"]["positions"][0]
    assert old["action"] == "sell"
    stopped = ExitAgent().run({"egx_daily": {"AAA": d}, "positions": [
        {**pos, "entry_price": 20.0, "entry_date": idx[-3]}]})["result"]["positions"][0]
    assert stopped["action"] == "sell" and "stop" in stopped["why"]


def test_fund_package_has_no_broker_or_login_code():
    src = " ".join(p.read_text().lower() for p in Path("backend/quantfund/fund").glob("*.py"))
    for banned in ("paper_broker", "place_order", "submit_order", "cancel_order", "thndr.",
                   "password", "import requests"):
        assert banned not in src


def test_walk_forward_uses_only_past_quarters_and_metrics():
    idx = pd.bdate_range("2023-01-02", periods=600)
    a = pd.Series(np.linspace(1, 2, 600), index=idx)
    b = pd.Series(np.linspace(1, 1.2, 600), index=idx)
    _eq, picks = walk_forward_select({"a": a, "b": b})
    assert picks[0][1] == "cash" and picks[1][1] == "cash"
    assert all(p == "a" for _, p in picks[2:])
    m = metrics(a * 100)
    assert round(m["total_return_pct"]) == 100 and m["max_drawdown_pct"] == 0


def test_universe_files_load():
    egx, us = load_universe("egx"), load_universe("us")
    assert len(egx) > 200 and "COMI" in egx
    assert len(us) > 100 and all(":" in s for s in us)


def test_tradingview_reader_parses_frames_without_network():
    from quantfund.fund.data import _frame, _tv_daily

    bars = {"s1": {"s": [{"i": 0, "v": [1704067200, 10, 11, 9, 10.5, 1000]},
                         {"i": 1, "v": [1704153600, 10.5, 12, 10, 11.5, 2000]}]}}

    class FakeWS:
        def __init__(self):
            self.sent, self.queue = [], ["~m~4~m~~h~1" + _frame("timescale_update", ["cs", bars]),
                                         _frame("series_completed", ["cs", "s1"])]

        def send(self, x):
            self.sent.append(x)

        def recv(self):
            return self.queue.pop(0)

    ws = FakeWS()
    df = _tv_daily(ws, "EGX:COMI", 10)
    assert list(df["close"]) == [10.5, 11.5]
    assert "~m~4~m~~h~1" in ws.sent  # heartbeat echoed
    assert not any("password" in s or "auth_token\",[\"ey" in s for s in ws.sent)


def test_sheet_export_is_read_and_its_labels_kept(tmp_path):
    from quantfund.fund.fundamental import load_fundamentals

    csv = tmp_path / "strategies.csv"
    csv.write_text(
        "Ticker,Stock,Sector,Investable,ClosePrice,EPS,BVPS,GrossProfitMargin,ROAE,"
        "Total score,Total rank,Investable rank,Total Strategy\n"
        'AAA.CA,A,S1,Yes,"1,174.00",27.09,37.27,42.1%,79.7%,83.6,1,1,Buy\n'
        "BBB.CA,B,S1,No,3.43,(0.50),1.00,(5.0%),2.0%,81.1,2,,DontBuy\n"
        "CCC.CA,C,S2,Yes,66.92,4.00,30.00,30.0%,20.0%,79.2,3,2,Buy\n")
    df = load_fundamentals(str(csv))
    assert list(df["ticker"]) == ["AAA", "BBB", "CCC"]
    assert df.loc[0, "price"] == 1174.0 and df.loc[1, "eps_ttm"] == -0.5
    assert abs(df.loc[0, "gross_margin"] - 0.421) < 1e-9
    out = rank_fundamentals(df)
    assert set(out["source"]) == {"sheet"}
    assert out.set_index("ticker").loc["AAA", "label"] == "Buy"
    assert "port_rank" in out


def test_snapshot_forward_test_buys_next_open():
    from quantfund.fund.report import snapshot_forward_test

    idx = pd.bdate_range("2026-10-14", periods=5)
    up = pd.DataFrame({"open": [9, 10, 10, 10, 10], "high": 12, "low": 9,
                       "close": [9, 10, 11, 11, 12], "volume": 1}, index=idx)
    down = up.assign(close=[9, 10, 9, 9, 8])
    ranking = pd.DataFrame({"ticker": ["UP", "DN"], "rank": [1, 2], "label": ["Buy", "DontBuy"]})
    res = snapshot_forward_test({"UP": up, "DN": down}, ranking, "2026-10-15", cost_bps=0)
    assert round(res["Buy (top 15)"]["avg_return_pct"]) == 20   # 10 -> 12, bought on 16 Oct open
    assert round(res["DontBuy"]["avg_return_pct"]) == -20


def test_ml_gate_trains_only_on_closed_past_trades():
    pytest.importorskip("sklearn")
    from quantfund.fund.ml_filter import FEATURES, walk_forward_gate

    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2021-01-04", periods=700)
    n = 600
    lab = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    lab["date"] = rng.choice(dates[:650], n)
    lab["exit_date"] = lab["date"] + pd.Timedelta(days=14)
    lab["trade_ret"] = 0.05 * lab["ret"] + rng.normal(0, 0.02, n)
    lab.loc[lab["date"] > dates[640], "exit_date"] = pd.NaT  # still open: never a label
    g = walk_forward_gate(lab, min_train=100)
    first = g.loc[g["p_win"].notna(), "date"].min()
    q_start = pd.Timestamp(first).to_period("Q").start_time
    assert (lab["exit_date"] < q_start).sum() >= 100  # enough closed trades existed before it
    assert g.loc[g["date"] < q_start, "p_win"].isna().all()
    scored = g[g["p_win"].notna()]
    assert scored.loc[scored["keep"], "trade_ret"].mean() > scored.loc[~scored["keep"], "trade_ret"].mean()
