"""The agentic fund: three scanner agents feed a portfolio and risk agent; a coordinator runs them.

Every agent is signal-only.  Nothing here can place, change or cancel an order or sign in to a
broker: the output is a ranked list and a suggested portfolio that the owner acts on by hand.
"""
from __future__ import annotations

import math

import pandas as pd

from ..agents.base import BaseAgent
from .fundamental import rank_fundamentals
from .strategy_rules import bb8_signals, rsi2_signals
from .technical import egx_regime, v7_signals

LIMITS = {"max_positions": 3, "leverage": 1.0, "free_orders_per_month": 50, "liquidity_cap": 0.10}


def _last_bar(daily: dict) -> pd.Timestamp | None:
    return max((d.index.max() for d in daily.values() if len(d)), default=None)


def _latest(signals: pd.DataFrame, asof: pd.Timestamp | None) -> pd.DataFrame:
    """Only signals from the as-of session (default: the market's last bar) are actionable."""
    if signals is None or signals.empty or asof is None:
        return pd.DataFrame()
    return signals[signals["date"] == asof]


class TechnicalScannerAgent(BaseAgent):
    agent_id = "fund.technical"
    name = "Technical scanner (EGX Winning Scanner v7)"
    mandate = "Find EGX volume-spike breakouts on the closed daily bar while the market switch is on."

    def run(self, context: dict) -> dict:
        regime = egx_regime(context.get("egx30"), context.get("egx70ewi"))
        daily = context.get("egx_daily") or {}
        sig = _latest(v7_signals(daily, regime), context.get("asof") or _last_bar(daily))
        last = context.get("asof") or _last_bar(daily)
        on = bool(regime.reindex([last], method="ffill").iloc[0]) if len(regime) and last else False
        return self.envelope({"market_switch_on": on, "signals": sig.to_dict("records")})


class StrategyScannerAgent(BaseAgent):
    agent_id = "fund.strategy"
    name = "Strategy scanner (BB-8 EGX breakout, US RSI(2))"
    mandate = "Arm EGX consolidation-breakout buy-stops and US RSI(2) pullback entries."

    def run(self, context: dict) -> dict:
        regime = egx_regime(context.get("egx30"), context.get("egx70ewi"))
        frames = []
        if context.get("egx_daily"):
            egx = context["egx_daily"]
            frames.append(_latest(bb8_signals(egx, regime), context.get("asof") or _last_bar(egx)))
        if context.get("us_daily"):
            us = context["us_daily"]
            frames.append(_latest(rsi2_signals(us), context.get("asof") or _last_bar(us)))
        sig = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) \
            else pd.DataFrame()
        return self.envelope({"signals": sig.to_dict("records")})


class FundamentalAgent(BaseAgent):
    agent_id = "fund.fundamental"
    name = "Fundamental scanner (29-strategy ranker)"
    mandate = "Rank EGX stocks on value, GARP, quality, strength, growth and classic screens."

    def run(self, context: dict) -> dict:
        f = context.get("fundamentals")
        if f is None or len(f) == 0:
            return self.envelope({"ranking": [], "note": "No fundamentals file supplied."})
        ranked = rank_fundamentals(f)
        return self.envelope({"ranking": ranked.to_dict("records")})


class PortfolioRiskAgent(BaseAgent):
    agent_id = "fund.portfolio"
    name = "Portfolio and risk agent"
    mandate = ("Turn candidates into at most 3 positions, own cash only, sized by slot and "
               "liquidity, within the free monthly order budget.")

    def run(self, context: dict) -> dict:
        cands = pd.DataFrame(context.get("candidates", []))
        held = {str(s).upper() for s in context.get("held", [])}
        capital = float(context.get("capital", 0.0))
        orders_used = int(context.get("orders_used_this_month", 0))
        slots = max(0, LIMITS["max_positions"] - len(held))
        budget_left = LIMITS["free_orders_per_month"] - orders_used
        picks, notes = [], []
        if budget_left < 2:
            notes.append("Free order budget for this month is used up: no new entries suggested.")
            slots = 0
        if slots and len(cands):
            cands = cands[~cands["symbol"].str.upper().isin(held)].drop_duplicates("symbol")
            for c in cands.head(slots).to_dict("records"):
                slot_cash = capital / LIMITS["max_positions"] if capital else None
                turn = c.get("turnover20")
                if slot_cash and turn and math.isfinite(turn):
                    slot_cash = min(slot_cash, LIMITS["liquidity_cap"] * turn)
                c["suggested_cash"] = round(slot_cash, 2) if slot_cash else None
                c["suggested_shares"] = (int(slot_cash // c["entry_ref"])
                                         if slot_cash and c.get("entry_ref") else None)
                picks.append(c)
        if not slots and len(held) >= LIMITS["max_positions"]:
            notes.append("Already holding 3 positions: no new entries until one exits.")
        return self.envelope({"suggested_entries": picks, "open_slots": slots,
                              "orders_left_this_month": budget_left, "limits": LIMITS,
                              "notes": notes})


PRIORITY = {"EGX-V7": 0, "EGX-BB8": 1, "US-RSI2": 2}


class FundCoordinator(BaseAgent):
    agent_id = "fund.coordinator"
    name = "Agentic fund coordinator"
    mandate = "Run the three scanners, merge and rank their signals, and ask the risk agent for a portfolio."

    def __init__(self):
        self.technical, self.strategy = TechnicalScannerAgent(), StrategyScannerAgent()
        self.fundamental, self.portfolio = FundamentalAgent(), PortfolioRiskAgent()

    def run(self, context: dict) -> dict:
        t = self.technical.run(context)["result"]
        s = self.strategy.run(context)["result"]
        f = self.fundamental.run(context)["result"]
        cands = pd.DataFrame(t["signals"] + s["signals"])
        ranking = pd.DataFrame(f.get("ranking", []))
        if len(cands):
            if len(ranking) and "ticker" in ranking:
                lab = ranking.set_index(ranking["ticker"].astype(str).str.upper())
                cands["fundamental_label"] = cands["symbol"].str.upper().map(lab["label"])
                cands["fundamental_rank"] = cands["symbol"].str.upper().map(lab["rank"])
            cands["priority"] = cands["strategy"].map(PRIORITY).fillna(9)
            cands = cands.sort_values(["priority", "score"], ascending=[True, False])
        p = self.portfolio.run({**context, "candidates": cands.to_dict("records")})["result"]
        top = ranking.head(15).to_dict("records") if len(ranking) else []
        return self.envelope({"market_switch_on": t["market_switch_on"],
                              "candidates": cands.to_dict("records"), "portfolio": p,
                              "fundamental_top15": top})

