from dataclasses import dataclass

from .config import settings
from .models import ResearchProposal


@dataclass
class RiskDecision:
    approved: bool
    reasons: list[str]
    max_notional: float


class RiskManager:
    """Deterministic risk gate. Never delegate this control to an LLM."""

    def review(self, proposal: ResearchProposal, equity: float, gross_exposure: float = 0.0,
               daily_pnl_pct: float = 0.0, drawdown_pct: float = 0.0) -> RiskDecision:
        reasons: list[str] = []
        if equity <= 0:
            reasons.append("Equity must be positive.")
        if proposal.entry <= 0 or proposal.stop <= 0 or proposal.target <= 0:
            reasons.append("Entry, stop and target must be positive.")
        if proposal.direction not in {"long", "short"}:
            reasons.append("Direction must be long or short.")
        if proposal.direction == "long" and not (proposal.stop < proposal.entry < proposal.target):
            reasons.append("Long proposal must satisfy stop < entry < target.")
        if proposal.direction == "short" and not (proposal.target < proposal.entry < proposal.stop):
            reasons.append("Short proposal must satisfy target < entry < stop.")
        if proposal.data_status != "validated":
            reasons.append("Market data is not marked validated.")
        if daily_pnl_pct <= -settings.max_daily_loss_pct:
            reasons.append("Daily loss circuit breaker reached.")
        if drawdown_pct >= settings.max_drawdown_pct:
            reasons.append("Maximum drawdown circuit breaker reached.")
        available_exposure = max(0.0, equity * settings.max_gross_exposure_pct - gross_exposure)
        risk_budget = equity * settings.max_trade_risk_pct
        stop_distance_pct = abs(proposal.entry - proposal.stop) / proposal.entry if proposal.entry else 1
        risk_notional = risk_budget / stop_distance_pct if stop_distance_pct > 0 else 0
        max_notional = min(equity * settings.max_position_pct, available_exposure, risk_notional)
        if max_notional <= 0:
            reasons.append("No available risk or exposure budget.")
        return RiskDecision(not approved_reasons(reasons), reasons, max_notional)


def approved_reasons(reasons: list[str]) -> bool:
    return len(reasons) == 0
