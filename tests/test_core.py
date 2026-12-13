from quantfund.agents import AgentRegistry
from quantfund.models import AgentTask, Market, ResearchProposal, TaskStatus, Timeframe
from quantfund.paper_broker import PaperBroker
from quantfund.risk import RiskManager
from quantfund.workflow import ResearchOrchestrator


def proposal(**overrides):
    data = dict(symbol="AAPL", market=Market.US, timeframe=Timeframe.H4, strategy="trend_pullback",
                direction="long", entry=100, stop=98, target=106, confidence=0.7,
                evidence=["Example only"], data_status="validated")
    data.update(overrides)
    return ResearchProposal(**data)


def test_registry_has_specialist_roles():
    roles = {x["id"] for x in AgentRegistry().list()}
    assert {"cio", "quant_researcher", "technical_analyst", "cro",
            "backtesting", "portfolio_manager"} <= roles


def test_orchestrator_runs_and_waits_for_human_review():
    flow = ResearchOrchestrator()
    task = flow.create_task(AgentTask(title="Data audit", objective="Check source coverage",
                                      assigned_agent="data_engineer"))
    result = flow.run_task(task.id)
    assert result.status == TaskStatus.REVIEW
    assert result.result["execution_authority"] == "none"


def test_unknown_agent_is_rejected():
    flow = ResearchOrchestrator()
    task = AgentTask(title="Bad task", objective="x", assigned_agent="unknown")
    try:
        flow.create_task(task)
    except KeyError:
        return
    raise AssertionError("Unknown agent should be rejected")


def test_risk_rejects_unvalidated_data():
    decision = RiskManager().review(proposal(data_status="unverified"), equity=100_000)
    assert not decision.approved
    assert any("not marked validated" in x for x in decision.reasons)


def test_risk_accepts_well_formed_validated_setup_with_bounded_size():
    decision = RiskManager().review(proposal(), equity=100_000)
    assert decision.approved
    assert 0 < decision.max_notional <= 5_000


def test_risk_rejects_invalid_long_levels():
    decision = RiskManager().review(proposal(stop=101), equity=100_000)
    assert not decision.approved


def test_paper_broker_simulates_slippage():
    order = PaperBroker().submit(proposal(), quantity=10, simulated_slippage_bps=10)
    assert order.paper_only
    assert order.simulated_fill_price > order.reference_price


def test_paper_broker_rejects_unvalidated_data():
    try:
        PaperBroker().submit(proposal(data_status="unverified"), quantity=1)
    except ValueError:
        return
    raise AssertionError("Unvalidated data must not be paper-traded")
