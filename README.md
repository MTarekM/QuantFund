# QuantFund

**A multi-agent quantitative research and paper-trading organization for Egyptian and US equities.**

QuantFund is designed as a research organization rather than a chart dashboard. Specialized agents propose, challenge, validate and monitor research. A governed coordinator moves work through explicit stages, while risk controls sit outside the agents and cannot be overridden by an LLM.

## Initial mandate

- **Markets:** Egyptian Exchange (EGX) and US listed equities.
- **Style:** swing research across 15-minute, 4-hour and daily bars.
- **Operating mode:** autonomous research and simulated paper trading.
- **Execution:** no live broker integration, no live orders, and no live trading credentials.
- **Governance:** reproducible research, independent risk veto, versioned evidence and audit trail.

## Agent organization

| Agent | Responsibility |
|---|---|
| CIO | Sets research priorities and reviews portfolio-level conclusions |
| Research Director | Coordinates research questions and challenges unsupported claims |
| Quant Researcher | Develops statistically testable hypotheses |
| Technical Analyst | Studies multi-timeframe price/volume structure |
| ML Scientist | Designs leakage-aware predictive experiments |
| Data Engineer | Validates market data, calendars and corporate actions |
| Backtesting Agent | Runs cost-aware, walk-forward strategy evaluation |
| Portfolio Manager | Converts approved research into paper allocations |
| Chief Risk Officer | Enforces exposure, drawdown and trade-risk limits; can veto |
| Execution Researcher | Models fills, spreads, slippage and liquidity |
| CTO | Owns platform architecture, reliability, security and engineering standards |
| Compliance & Audit | Checks permissions, provenance and complete audit records |

Agents produce structured proposals and evidence. They do not receive authority to bypass risk checks or place real orders.

## Agentic fund (scanner agents)

The `quantfund.fund` package runs the EGX technical scanner, the strategy scanner (BB-8, US RSI(2)),
an ML entry filter and the 29-strategy fundamental ranker as signal-only agents, with regime,
exit, risk (3 positions, no leverage), allocation and daily report agents around them. See [docs/AGENTIC_FUND.md](docs/AGENTIC_FUND.md) for use and for what the
backtest can and cannot show.

## Architecture

- **API:** FastAPI service under `backend/quantfund/api`.
- **Agent layer:** isolated role implementations under `backend/quantfund/agents`.
- **Orchestration:** deterministic workflow state machine plus an optional bounded structured-output LLM runtime and sequential CRO/CIO-governed specialist panel.
- **Research:** causal OHLCV features, multi-timeframe hypotheses, a conservative OHLCV backtester, and a provenance-aware market-data adapter contract with structural quality checks. Backtest runs can be registered with strategy/version metadata, an ordered OHLCV SHA-256 fingerprint, parameters, metrics and a full trade ledger. A reviewed strategy registry exposes three baseline strategies, a walk-forward evaluation API supports an untouched final holdout, and a batch sweep evaluates all registered strategies on identical splits with linked experiment records and no automatic winner selection. An optional tool-free structured-output LLM runtime can analyze specialist tasks when configured; without credentials it explicitly uses deterministic fallback. Completed and failed agent runs are retained with prompt/model metadata and request/response fingerprints. A sequential multi-specialist critique panel requires CRO review and final CIO synthesis.
- **Risk:** independent pre-trade and portfolio constraints.
- **Paper broker:** simulated orders and fills only.
- **Storage:** SQLite persists research tasks, task audit history, simulated paper orders, experiments and specialist agent-run/panel audit records across API restarts. PostgreSQL and multi-process concurrency are future deployment work.
- **Web UI:** static dashboard in `web/` with task commissioning, sequential specialist panel and registered-strategy sweep controls.
- **Tests:** pytest.

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
uvicorn quantfund.api.main:app --reload
```

Open:
- API docs: http://127.0.0.1:8000/docs
- Dashboard: http://127.0.0.1:8000/

Run tests:

```bash
pytest
```

## Configuration

Copy `.env.example` to `.env` and review every setting. The default environment is paper-only. For shared deployments, set `QUANTFUND_API_KEY`; local development can leave it blank. LLM credentials are server-side only. No brokerage secrets are required or consumed.

Market-data integrations are intentionally adapter-based. Caller-supplied OHLCV datasets can be imported from JSON or CSV, validated, fingerprinted and persisted for repeatable strategy sweeps, but the current supplied-bars adapter does not connect to a remote provider. Naive CSV timestamps require an explicit source timezone. Its validation endpoint distinguishes structurally valid bars from verified provenance; user-supplied bars always remain unverified and are not eligible for paper orders. Until licensed EGX/US sources, corporate-action policies, exchange calendars and provider-specific checks are configured, the system must not label data as validated. The API currently blocks paper-order submission and reports risk reviews as unapproved until a trusted market-data provider is configured; client-supplied `data_status=validated` is not sufficient.

## Research integrity rules

1. No look-ahead leakage, survivorship bias or silent symbol-universe changes.
2. Include commissions, exchange fees, taxes where applicable, spread, slippage and liquidity constraints.
3. Use chronological splits, walk-forward evaluation and a genuinely untouched holdout.
4. Record data, code, configuration and model versions for every experiment.
5. Compare against simple baselines; report failed experiments and uncertainty.
6. A backtest is not evidence of future profitability.
7. The CRO has an independent veto. Agent consensus cannot override a hard risk rule.
8. Paper orders are simulated. Live execution is intentionally absent from this codebase.

## Current release status

This is an early engineering foundation: FastAPI service, twelve specialist roles, governed task workflow, optional structured-output LLM runtime and sequential CRO/CIO critique panel (both require provider configuration), SQLite persistence for tasks, paper orders, datasets, experiments and agent audit records, a reviewed versioned strategy registry, causal walk-forward evaluation, optional untouched holdout, batch strategy sweeps, synchronized multi-asset portfolio risk analytics, and JSON/CSV dataset import. User-supplied data remains unverified; no remote EGX or US market-data provider is connected. Data validation does not yet verify provider identity, licensing, exchange-calendar completeness or corporate-action adjustments. Backtests still simplify exchange-specific taxes, liquidity and market impact. Paper-order submission remains blocked until a trusted data provider is implemented and verified. SQLite is suitable only for a single-process starter deployment; PostgreSQL, worker isolation and production security controls remain future work. No production LLM or validated live market feed is configured. Do not interpret seeded/demo data or example strategy outputs as investment recommendations.

A non-root Docker Compose starter, optional API-key authentication, persistence-aware readiness probe and online SQLite backup utility are included. Containerized deployment is available via `docker compose up --build -d`; see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

See [docs/SECURITY.md](docs/SECURITY.md), [docs/AI_AGENT_RUNTIME.md](docs/AI_AGENT_RUNTIME.md), [docs/PORTFOLIO_RISK.md](docs/PORTFOLIO_RISK.md), [docs/STRATEGY_REGISTRY.md](docs/STRATEGY_REGISTRY.md) and [docs/STRATEGY_EVALUATION.md](docs/STRATEGY_EVALUATION.md).

See [docs/ROADMAP.md](docs/ROADMAP.md), [docs/GOVERNANCE.md](docs/GOVERNANCE.md) and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and [docs/WALK_FORWARD.md](docs/WALK_FORWARD.md).
