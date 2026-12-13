# QuantFund roadmap

## Phase 0 — Foundation (implemented starter scope)
- Repository structure, FastAPI service and starter dashboard.
- Twelve registered specialist roles with explicit mandates and no execution authority.
- Task creation, specialist dispatch, audit events and human review.
- SQLite persistence for research tasks, task audit history and simulated paper orders.
- Provenance-aware supplied-data validation contract; no remote market feed is bundled.
- Basic next-bar OHLCV backtester with fees, slippage and conservative stop/target handling.
- Independent deterministic risk gate.
- Simulated paper broker with slippage and data-validation guard.
- Basic test suite.

## Phase 1 — Reliable data (next)
- Upgrade SQLite storage with schema migrations, backup/restore and explicit concurrency controls before multi-worker deployment.
- Select licensed EGX and US market-data providers.
- Implement symbol master, exchange calendars, timezone normalization and corporate-action handling.
- Add historical and streaming adapters with provenance metadata.
- Validate missing bars, duplicates, outliers, stale quotes and adjusted/unadjusted prices.
- Persist raw immutable data and versioned normalized datasets.

## Phase 2 — Research and validation
- Persisted experiment registry with strategy/version metadata, parameters, ordered OHLCV SHA-256 dataset fingerprints, code-version field, metrics and trade ledger (implemented; caller-supplied data remains explicitly unverified).
- Indicator and feature library for 15m, 4h and daily data.
- Hypothesis registry with pre-registered acceptance criteria.
- Event-driven backtester with realistic fees, taxes, spread, slippage and liquidity.
- Chronological expanding-window walk-forward evaluator with per-decision causal signal callbacks (implemented as a Python research module; not yet exposed as an HTTP endpoint).
- Reviewed, versioned strategy allowlist with causal callbacks for EMA momentum, trend pullback and volatility breakout (implemented; baseline hypotheses only).
- Registered strategy walk-forward evaluation API with flat and long-only buy-and-hold fold references, experiment persistence and strategy/version metadata (implemented; user-supplied data remains unverified).\n- Optional final chronological untouched holdout evaluation, reported separately from development walk-forward folds (implemented; user must freeze strategy and parameters before inspection).
- Batch evaluation of every registered strategy on identical splits, with linked experiment records and no automatic winner selection (implemented).
- Exact-dataset, exact-strategy-version experiment replay with parent linkage and fingerprint verification (implemented).
- Benchmark, regime, robustness, parameter-sensitivity and multiple-testing reports.

## Phase 3 — Agent intelligence
- Optional OpenAI-compatible structured-output LLM adapter with role prompts, bounded context/token/time budgets, Pydantic validation, no tool/execution authority and persistent run audit records (implemented; disabled until configured).
- Sequential multi-specialist critique panel with CRO review, final CIO synthesis and persistent partial-failure audit (implemented; requires configured LLM).
- Retrieval restricted to approved research/data sources.
- Independent red-team agents and evidence-grounded retrieval remain future work.
- Agent run budgets, timeouts, retries, provenance and version tracking.
- Human approval before strategies can enter paper deployment.

## Phase 4 — Paper portfolio
- Synchronized daily multi-asset historical risk analytics with VaR/CVaR, volatility, drawdown, Sharpe and correlation reporting (implemented; long-only, daily-rebalanced and cost-free assumptions).
- Corporate-action-aware portfolio accounting.
- Position, sector, country, liquidity and correlation constraints.
- Simulated order types, partial fills, rejected orders and market impact.
- Daily reconciliation, P&L attribution and risk monitoring.

## Phase 5 — Production hardening
- Optional shared API-key authentication with signed eight-hour browser sessions (implemented baseline; full IAM and rate limiting remain future work).
- Non-root Docker image and localhost-bound, persistent-volume single-process Compose deployment (implemented starter deployment).
- Online SQLite backup utility with integrity verification and SHA-256 report (implemented; off-host retention and restore drills remain operational tasks).
- PostgreSQL, Redis queue and worker isolation.
- Authentication, roles, secrets management and audit retention.
- Observability, alerting, backup/restore and disaster recovery.
- Independent security and model-risk review.

Live trading is not on the current implementation path. It requires a separate explicit governance and safety review and must not be enabled by configuration alone.
