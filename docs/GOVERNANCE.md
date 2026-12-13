# Research and risk governance

## Authority boundaries
- Research agents may propose, analyze and critique. They cannot submit orders.
- The orchestrator controls workflow state; agents cannot self-approve.
- The CRO risk service is deterministic and independent of agent prose.
- A human reviewer must approve completed research before promotion to a paper strategy.
- The paper broker is a simulator and contains no live broker API.

## Evidence requirements
Every proposal should identify symbol, market, timeframe, data source, timestamp range, strategy version, configuration version, assumptions, costs, out-of-sample results and known limitations.

## Risk policy defaults
- Maximum single position: 5% of equity.
- Maximum gross exposure: 80% of equity.
- Maximum risk budget per trade: 0.5% of equity.
- Daily loss circuit breaker: 2%.
- Portfolio drawdown circuit breaker: 10%.

These are conservative software defaults, not personalized investment recommendations. They must be calibrated and tested before paper deployment.

## Research integrity
No strategy may be promoted based solely on in-sample performance. Report net returns after costs, drawdown, volatility, Sharpe/Sortino, turnover, exposure, trade count, capacity and confidence intervals where appropriate. Guard against look-ahead, survivorship, selection and multiple-testing biases.

## Market-specific controls
EGX and US trading calendars, settlement, tick sizes, price limits, short-sale constraints, taxes, fees and corporate-action conventions must be represented separately. Never assume US market rules apply to EGX securities.

## Security
Never commit API keys, brokerage credentials, private customer data or account identifiers. The starter application is local development software and is not production-hardened.
