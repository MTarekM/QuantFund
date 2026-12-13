from .base import BaseAgent


class CIOAgent(BaseAgent):
    agent_id, name = "cio", "Chief Investment Officer"
    mandate = "Set priorities and synthesize approved research."

    def run(self, context: dict) -> dict:
        return self.envelope({"decision": "review_required", "note": "Requires completed specialist evidence."})


class ResearchDirectorAgent(BaseAgent):
    agent_id, name = "research_director", "Research Director"
    mandate = "Coordinate hypotheses and challenge evidence quality."

    def run(self, context: dict) -> dict:
        return self.envelope({"checklist": ["hypothesis", "baseline", "out_of_sample", "costs", "limitations"]})


class QuantResearchAgent(BaseAgent):
    agent_id, name = "quant_researcher", "Quantitative Researcher"
    mandate = "Translate ideas into falsifiable statistical hypotheses."

    def run(self, context: dict) -> dict:
        return self.envelope({"required_inputs": ["timestamped_bars", "universe_history", "cost_model"],
                              "status": "awaiting_validated_data"})


class TechnicalAnalystAgent(BaseAgent):
    agent_id, name = "technical_analyst", "Multi-timeframe Technical Analyst"
    mandate = "Analyze price and volume across 15m, 4h and daily bars."

    def run(self, context: dict) -> dict:
        return self.envelope({"timeframes": ["15m", "4h", "1d"], "status": "awaiting_market_data"})


class MLScientistAgent(BaseAgent):
    agent_id, name = "ml_scientist", "Machine Learning Scientist"
    mandate = "Design leakage-aware predictive experiments and calibration."

    def run(self, context: dict) -> dict:
        return self.envelope({"requirements": ["chronological_split", "purged_validation",
                                               "calibration", "feature_ablation"],
                              "status": "experiment_not_run"})


class DataEngineerAgent(BaseAgent):
    agent_id, name = "data_engineer", "Market Data Engineer"
    mandate = "Validate source provenance, timestamps, calendars and corporate actions."

    def run(self, context: dict) -> dict:
        return self.envelope({"markets": ["EGX", "US"], "status": "adapter_required"})


class BacktestingAgent(BaseAgent):
    agent_id, name = "backtesting", "Backtesting & Validation"
    mandate = "Evaluate strategies with walk-forward testing and realistic frictions."

    def run(self, context: dict) -> dict:
        return self.envelope({"required_costs": ["commission", "fees", "taxes", "spread", "slippage"],
                              "status": "awaiting_strategy_and_data"})


class PortfolioManagerAgent(BaseAgent):
    agent_id, name = "portfolio_manager", "Portfolio Manager"
    mandate = "Translate approved research into diversified paper allocations."

    def run(self, context: dict) -> dict:
        return self.envelope({"status": "requires_cro_clearance", "live_execution": False})


class CROAgent(BaseAgent):
    agent_id, name = "cro", "Chief Risk Officer"
    mandate = "Independently veto proposals that breach risk policy."

    def run(self, context: dict) -> dict:
        return self.envelope({"authority": "independent_veto", "status": "risk_review_required"})


class ExecutionResearchAgent(BaseAgent):
    agent_id, name = "execution_researcher", "Execution Researcher"
    mandate = "Model liquidity, spread, slippage and simulated fill quality."

    def run(self, context: dict) -> dict:
        return self.envelope({"status": "paper_simulation_only", "live_execution": False})


class CTOAgent(BaseAgent):
    agent_id, name = "cto", "Chief Technology Officer"
    mandate = "Own platform architecture, reliability, security and engineering standards."

    def run(self, context: dict) -> dict:
        return self.envelope({"checks": ["service_health", "data_lineage", "secrets_hygiene",
                                         "reproducible_builds"], "status": "engineering_review"})


class ComplianceAuditAgent(BaseAgent):
    agent_id, name = "compliance_audit", "Compliance & Audit"
    mandate = "Check provenance, permissions, model versions and audit completeness."

    def run(self, context: dict) -> dict:
        return self.envelope({"checks": ["source_provenance", "versioning", "paper_only", "audit_trail"]})


class AgentRegistry:
    def __init__(self):
        agents = [CIOAgent(), ResearchDirectorAgent(), QuantResearchAgent(), TechnicalAnalystAgent(),
                  MLScientistAgent(), DataEngineerAgent(), BacktestingAgent(), PortfolioManagerAgent(),
                  CROAgent(), ExecutionResearchAgent(), CTOAgent(), ComplianceAuditAgent()]
        self._agents = {agent.agent_id: agent for agent in agents}

    def list(self) -> list[dict]:
        return [{"id": a.agent_id, "name": a.name, "mandate": a.mandate,
                 "execution_authority": "none"} for a in self._agents.values()]

    def get(self, agent_id: str) -> BaseAgent:
        if agent_id not in self._agents:
            raise KeyError(agent_id)
        return self._agents[agent_id]
