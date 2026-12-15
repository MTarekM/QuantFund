"""The agentic fund: regime, scanner, filter, exit, risk, allocation and report agents.

Every agent is signal-only.  Nothing here can place, change or cancel an order or sign in to a
broker: the output is a daily plan that the owner acts on by hand.

Which strategies may produce suggested buys is decided by evidence (docs/AGENTIC_FUND.md):
a strategy is "active" only where the cost-stressed backtest showed it adds value.  The rest
still run and are listed as "watch" (shown, never sized).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..agents.base import BaseAgent
from .fundamental import rank_fundamentals
from .strategy_rules import BB8_PARAMS, RSI2_PARAMS, bb8_signals, exit_indicators, rsi2_signals
from .technical import V7_PARAMS, atr, egx_regime, ema, v7_signals, v7_stop

LIMITS = {"max_positions": 3, "leverage": 1.0, "free_orders_per_month": 50,
          "liquidity_cap": 0.10, "dd_half": -0.08, "dd_pause": -0.15}

# The evidence behind each setting is in docs/AGENTIC_FUND.md.
MIX = {
    "EGX-V7": "active",   # beat EGX30 after costs; all 9 neighbouring thresholds profitable
    "EGX-BB8": "watch",   # profitable alone, but adding it lowered the combined book's return
    "US-RSI2": "watch",   # lost money after costs while SPY rose
    "ML_GATE": "off",     # walk-forward AUC 0.50: no skill; gating cut the book from 225 % to 16 % CAGR
    "FUND_BOOK": "watch",  # 15 Oct 2026 Buy list fell 10.1 % in 2 months vs 8.6 % for all ranked
}
PRIORITY = {"EGX-V7": 0, "EGX-BB8": 1, "US-RSI2": 2}


def _last_bar(daily: dict) -> pd.Timestamp | None:
    return max((d.index.max() for d in daily.values() if len(d)), default=None)


def _latest(signals: pd.DataFrame, asof: pd.Timestamp | None) -> pd.DataFrame:
    """Only signals from the as-of session (default: the market's last bar) are actionable."""
    if signals is None or signals.empty or asof is None:
        return pd.DataFrame()
    return signals[signals["date"] == asof]


class RegimeAgent(BaseAgent):
    agent_id = "fund.regime"
    name = "Market regime"
    mandate = "Say whether the EGX market switch is on (EGX70 EWI above EMA20/50, EGX30 20-day up)."

    def run(self, context: dict) -> dict:
        reg = egx_regime(context.get("egx30"), context.get("egx70ewi"))
        last = context.get("asof") or _last_bar(context.get("egx_daily") or {})
        on = bool(reg.reindex([last], method="ffill").fillna(False).iloc[0]) \
            if len(reg) and last is not None else False
        return self.envelope({"market_switch_on": on,
                              "asof": str(pd.Timestamp(last).date()) if last is not None else None,
                              "checks": regime_checks(context.get("egx30"), context.get("egx70ewi"),
                                                      last),
                              "regime_series": reg})


def regime_checks(egx30, egx70ewi, asof) -> list[str]:
    """The three parts of the market switch on `asof`, in plain words, so the owner sees why."""
    if egx30 is None or egx70ewi is None or egx30.empty or egx70ewi.empty or asof is None:
        return ["Index data missing, so the switch stays off."]
    b, m = egx70ewi["close"].loc[:asof], egx30["close"].loc[:asof]
    if len(b) < 50 or len(m) < 21:
        return ["Too little index history, so the switch stays off."]
    e20, e50 = ema(b, 20).iloc[-1], ema(b, 50).iloc[-1]
    r20 = 100 * (m.iloc[-1] / m.iloc[-21] - 1)

    def mark(ok):
        return "yes" if ok else "no"

    last = b.iloc[-1]
    gap20, gap50 = 100 * (last / e20 - 1), 100 * (last / e50 - 1)
    return [f"EGX70 EWI {last:,.0f} above its EMA20 {e20:,.0f}: {mark(last > e20)} ({gap20:+.1f}%)",
            f"EGX70 EWI above its EMA50 {e50:,.0f}: {mark(last > e50)} ({gap50:+.1f}%)",
            f"EGX30 20-session return {r20:+.1f}%: {mark(r20 > 0)}"]


class TechnicalScannerAgent(BaseAgent):
    agent_id = "fund.technical"
    name = "Technical scanner (EGX Winning Scanner v7)"
    mandate = "Find EGX volume-spike breakouts on the closed daily bar while the market switch is on."

    def run(self, context: dict) -> dict:
        daily = context.get("egx_daily") or {}
        reg = context.get("regime_series")
        if reg is None:
            reg = egx_regime(context.get("egx30"), context.get("egx70ewi"))
        hist = v7_signals(daily, reg) if daily else pd.DataFrame()
        sig = _latest(hist, context.get("asof") or _last_bar(daily))
        return self.envelope({"signals": sig.to_dict("records"), "history": hist})


class StrategyScannerAgent(BaseAgent):
    agent_id = "fund.strategy"
    name = "Strategy scanner (BB-8 EGX breakout, US RSI(2))"
    mandate = "Arm EGX consolidation-breakout buy-stops and US RSI(2) pullback entries."

    def run(self, context: dict) -> dict:
        reg = context.get("regime_series")
        if reg is None:
            reg = egx_regime(context.get("egx30"), context.get("egx70ewi"))
        frames = []
        egx, us = context.get("egx_daily") or {}, context.get("us_daily") or {}
        if egx:
            frames.append(_latest(bb8_signals(egx, reg), context.get("asof") or _last_bar(egx)))
        if us:
            frames.append(_latest(rsi2_signals(us), context.get("asof_us") or _last_bar(us)))
        frames = [f for f in frames if len(f)]
        sig = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return self.envelope({"signals": sig.to_dict("records")})


class MLFilterAgent(BaseAgent):
    agent_id = "fund.ml_filter"
    name = "ML entry filter (gradient boosting on past v7 trades)"
    mandate = "Estimate each v7 signal's chance of a winning trade from trades that already closed."

    def run(self, context: dict) -> dict:
        v7 = [c for c in context.get("candidates", []) if c.get("strategy") == "EGX-V7"]
        hist, daily = context.get("v7_history"), context.get("egx_daily") or {}
        if not v7 or hist is None or len(hist) == 0:
            return self.envelope({"scores": {}, "mode": MIX["ML_GATE"]})
        try:
            from .ml_filter import FEATURES, feature_frame, fit_live_model, labelled_signals
            model = fit_live_model(labelled_signals(daily, hist))
        except ImportError:
            return self.envelope({"scores": {}, "mode": MIX["ML_GATE"],
                                  "note": "scikit-learn is not installed, so no ML scores."})
        scores = {}
        if model is not None:
            for c in v7:
                row = feature_frame(daily[c["symbol"]]).loc[[c["date"]], FEATURES]
                scores[c["symbol"]] = float(model.predict_proba(row)[:, 1][0])
        return self.envelope({"scores": scores, "mode": MIX["ML_GATE"]})


class FundamentalAgent(BaseAgent):
    agent_id = "fund.fundamental"
    name = "Fundamental scanner (29-strategy ranker)"
    mandate = "Rank EGX stocks on value, GARP, quality, strength, growth and classic screens."

    def run(self, context: dict) -> dict:
        f = context.get("fundamentals")
        if f is None or len(f) == 0:
            return self.envelope({"ranking": [], "note": "No fundamentals file supplied."})
        return self.envelope({"ranking": rank_fundamentals(f).to_dict("records")})


def position_status(d: pd.DataFrame, p: dict) -> dict:
    """Today's stop and exit state for one held position, from its entry to the last bar."""
    strat = p.get("strategy") or "EGX-V7"
    entry_date, entry = pd.Timestamp(p["entry_date"]), float(p["entry_price"])
    d = d.sort_index()
    after = d.loc[d.index > entry_date]
    stop = p.get("stop")
    if stop is None or (isinstance(stop, float) and math.isnan(stop)):
        if strat == "EGX-V7":
            a = atr(d.loc[:entry_date])
            stop = v7_stop(entry, float(a.iloc[-1]) if len(a) else float("nan"))
        elif strat == "EGX-BB8":
            stop = entry * (1 - BB8_PARAMS["pivot_stop"])
        else:
            stop = float("nan")
    stop, hh, trail_on, hit = float(stop), entry, False, False
    for _, bar in after.iterrows():  # walk forward so the trail only uses highs already seen
        if np.isfinite(stop) and bar["low"] <= stop:
            hit = True
            break
        hh = max(hh, bar["high"])
        if strat == "EGX-V7" and hh >= entry * (1 + V7_PARAMS["trail_trigger_pct"] / 100):
            trail_on, stop = True, max(stop, hh * (1 - V7_PARAMS["trail_pct"] / 100))
    n, last = len(after), d.iloc[-1]
    ind = exit_indicators(d).iloc[-1]
    action, why = "hold", ""
    if hit:
        action, why = "sell", "price has traded at or below the stop"
    elif strat == "EGX-V7" and n >= V7_PARAMS["hold_days"] - 1:
        action, why = "sell", f"{n + 1}th session tomorrow: sell at the close (10-session exit)"
    elif strat == "EGX-BB8" and n == BB8_PARAMS["check_session"] and last["close"] < entry:
        action, why = "sell", "session 5 closed below entry"
    elif strat == "EGX-BB8" and n > BB8_PARAMS["check_session"] and last["close"] < ind["ema10"]:
        action, why = "sell", "closed below EMA10"
    elif strat == "US-RSI2" and (last["close"] > ind["sma5"] or n >= RSI2_PARAMS["max_hold"]):
        action, why = "sell", "closed above SMA5 or held 10 sessions"
    return {"last_close": float(last["close"]), "sessions_held": n,
            "open_pnl_pct": round(100 * (last["close"] / entry - 1), 2),
            "stop": round(stop, 3) if np.isfinite(stop) else None, "trail_active": trail_on,
            "action": action, "why": why}


class ExitAgent(BaseAgent):
    agent_id = "fund.exit"
    name = "Exit and stop agent"
    mandate = "For each open position, give today's stop and say whether an exit rule has fired."

    def run(self, context: dict) -> dict:
        daily = {**(context.get("egx_daily") or {}), **(context.get("us_daily") or {})}
        out = []
        for p in context.get("positions") or []:
            d = daily.get(str(p["symbol"]).upper())
            if d is None or d.empty:
                out.append({**p, "action": "check by hand", "why": "no price data"})
            else:
                out.append({**p, **position_status(d, p)})
        return self.envelope({"positions": out})


class RiskAgent(BaseAgent):
    agent_id = "fund.risk"
    name = "Risk agent"
    mandate = ("At most 3 positions, own cash only, half size after an 8 % drawdown, pause after "
               "15 %, at most 10 % of 20-day traded value, and the 50 free orders a month.")

    def run(self, context: dict) -> dict:
        pos = context.get("positions") or []
        held = [p for p in pos if p.get("action") != "sell"]
        if not pos and context.get("held"):
            held = list(context["held"])
        selling = len(pos) - len(held) if pos else 0
        equity, peak = context.get("equity"), context.get("equity_peak")
        dd = equity / peak - 1 if equity and peak else 0.0
        mult, notes = 1.0, []
        if dd <= LIMITS["dd_pause"]:
            mult = 0.0
            notes.append(f"Drawdown {100 * dd:.1f}%: no new entries for 20 sessions.")
        elif dd <= LIMITS["dd_half"]:
            mult = 0.5
            notes.append(f"Drawdown {100 * dd:.1f}%: new positions at half size.")
        orders_left = LIMITS["free_orders_per_month"] - int(context.get("orders_used_this_month", 0))
        slots = max(0, LIMITS["max_positions"] - len(held)) if mult else 0
        if orders_left - selling < 2:
            slots = 0
            notes.append("The free order budget for this month is nearly used: no new entries.")
        elif len(held) >= LIMITS["max_positions"]:
            notes.append("Already holding 3 positions: no new entries until one exits.")
        capital = float(context.get("capital") or 0.0)
        cash = context.get("cash")
        return self.envelope({"open_slots": slots, "size_mult": mult,
                              "slot_cash": capital / LIMITS["max_positions"] * mult if capital else None,
                              "cash": float(cash) if cash is not None else None,
                              "orders_left_this_month": orders_left, "limits": LIMITS,
                              "notes": notes})


class AllocationAgent(BaseAgent):
    agent_id = "fund.allocation"
    name = "Allocation agent"
    mandate = "Fill open slots from active strategies only, best first, within cash and liquidity."

    def run(self, context: dict) -> dict:
        risk, cands = context["risk"], pd.DataFrame(context.get("candidates", []))
        held = {str(p["symbol"] if isinstance(p, dict) else p).upper()
                for p in (context.get("positions") or context.get("held") or [])}
        picks, cash = [], risk.get("cash")
        if risk["open_slots"] and len(cands):
            act = cands[cands.get("status", pd.Series("active", index=cands.index)) == "active"]
            act = act[~act["symbol"].str.upper().isin(held)].drop_duplicates("symbol")
            for c in act.head(risk["open_slots"]).to_dict("records"):
                amount = risk["slot_cash"]
                turn = c.get("turnover20")
                if amount and turn and math.isfinite(turn):
                    amount = min(amount, LIMITS["liquidity_cap"] * turn)
                if amount and cash is not None:
                    amount = min(amount, cash)
                    cash -= amount
                c["suggested_cash"] = round(amount, 2) if amount else None
                c["suggested_shares"] = (int(amount // c["entry_ref"])
                                         if amount and c.get("entry_ref") else None)
                picks.append(c)
        return self.envelope({"suggested_entries": picks})


def _f(x, fmt=".2f"):
    return format(x, fmt) if isinstance(x, (int, float)) and math.isfinite(x) else "?"


class ReportAgent(BaseAgent):
    agent_id = "fund.report"
    name = "Daily report"
    mandate = "Write the day's plan: exits first, then new entries, then the watch list."

    def run(self, context: dict) -> dict:
        r = context["result"]
        switch = "ON" if r["market_switch_on"] else "OFF"
        lines = [f"# Fund plan for {r['asof']}", "",
                 f"EGX market switch: {switch}. Signals only: you place every order yourself.",
                 *[f"- {c}" for c in r.get("regime_checks", [])], "", "## Open positions"]
        for p in r["exits"]:
            stop = f", stop {_f(p.get('stop'))}" if p.get("stop") else ""
            trail = " (trailing)" if p.get("trail_active") else ""
            what = f"SELL: {p['why']}" if p.get("action") == "sell" else p.get("action", "hold")
            lines.append(f"- {p['symbol']}: {what}{stop}{trail}")
        if not r["exits"]:
            lines.append("- None given.")
        lines += ["", "## New entries"]
        for c in r["entries"]:
            how = "buy-stop at" if c.get("entry_type") == "buystop" else "buy near the close,"
            fund = f", fundamental {c['fundamental_label']}" if c.get("fundamental_label") else ""
            ml = f", ML win chance {100 * c['ml_p_win']:.0f}%" if c.get("ml_p_win") is not None else ""
            lines.append(f"- {c['symbol']} ({c['strategy']}): {how} {_f(c.get('entry_ref'))}, "
                         f"stop {_f(c.get('stop'))}, about {c.get('suggested_shares') or '?'} "
                         f"shares{fund}{ml}")
        if not r["entries"]:
            lines.append("- None today.")
        watch = [c for c in r["candidates"] if c.get("status") != "active"]
        if watch:
            lines += ["", "## Watch only (not suggested; weaker in the backtest)"]
            lines += [f"- {c['symbol']} ({c['strategy']})" for c in watch]
        if r["fundamental_top"]:
            lines += ["", "## Fundamental Buy list (top 15)",
                      ", ".join(str(x.get("ticker")) for x in r["fundamental_top"])]
        lines += ["", "## Risk", *[f"- {n}" for n in r["risk"]["notes"]],
                  f"- Free orders left this month: {r['risk']['orders_left_this_month']}"]
        return self.envelope({"markdown": "\n".join(lines)})


class FundCoordinator(BaseAgent):
    agent_id = "fund.coordinator"
    name = "Agentic fund coordinator"
    mandate = "Run every agent in order and hand back one daily plan."

    def __init__(self):
        self.regime, self.technical = RegimeAgent(), TechnicalScannerAgent()
        self.strategy, self.ml = StrategyScannerAgent(), MLFilterAgent()
        self.fundamental, self.exit = FundamentalAgent(), ExitAgent()
        self.risk, self.alloc, self.report = RiskAgent(), AllocationAgent(), ReportAgent()

    def run(self, context: dict) -> dict:
        reg = self.regime.run(context)["result"]
        ctx = {**context, "regime_series": reg.pop("regime_series")}
        t = self.technical.run(ctx)["result"]
        s = self.strategy.run(ctx)["result"]
        f = self.fundamental.run(ctx)["result"]
        exits = self.exit.run(ctx)["result"]["positions"]
        cands = pd.DataFrame(t["signals"] + s["signals"])
        ranking = pd.DataFrame(f.get("ranking", []))
        if len(cands):
            cands["status"] = cands["strategy"].map(MIX).fillna("watch")
            if len(ranking) and "ticker" in ranking:
                lab = ranking.drop_duplicates("ticker")
                lab = lab.set_index(lab["ticker"].astype(str).str.upper())
                cands["fundamental_label"] = cands["symbol"].str.upper().map(lab["label"])
                cands["fundamental_rank"] = cands["symbol"].str.upper().map(lab["rank"])
            cands["priority"] = cands["strategy"].map(PRIORITY).fillna(9)
            cands = cands.sort_values(["priority", "score"], ascending=[True, False])
        recs = cands.to_dict("records")
        ml = {"scores": {}, "mode": "off"}
        if MIX["ML_GATE"] != "off":
            ml = self.ml.run({**ctx, "candidates": recs, "v7_history": t["history"]})["result"]
        for c in recs:
            c["ml_p_win"] = ml["scores"].get(c["symbol"]) if c["strategy"] == "EGX-V7" else None
            if ml["mode"] == "active" and c["ml_p_win"] is not None and c["ml_p_win"] < 0.5:
                c["status"] = "watch"
        risk = self.risk.run({**ctx, "positions": exits})["result"]
        alloc = self.alloc.run({**ctx, "risk": risk, "candidates": recs,
                                "positions": exits})["result"]
        result = {"asof": reg["asof"], "market_switch_on": reg["market_switch_on"], "mix": MIX,
                  "regime_checks": reg["checks"],
                  "exits": exits, "entries": alloc["suggested_entries"], "candidates": recs,
                  "risk": risk,
                  "fundamental_top": ranking.head(15).to_dict("records") if len(ranking) else []}
        result["report"] = self.report.run({"result": result})["result"]["markdown"]
        return self.envelope(result)
