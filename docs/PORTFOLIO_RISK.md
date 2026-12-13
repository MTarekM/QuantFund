# Portfolio risk analysis

QuantFund includes a historical, long-only portfolio risk analyzer for synchronized daily datasets.

## API

`POST /api/portfolio/risk`

```json
{
  "dataset_ids": ["dataset-id-1", "dataset-id-2"],
  "weights": {"COMI": 0.60, "AAPL": 0.30},
  "initial_equity": 100000
}
```

- Supply 1–25 persisted dataset IDs.
- Every dataset must be daily (`1d`), and only one dataset per symbol is allowed.
- All datasets must belong to the same market. EGX/EGP and US/USD portfolios cannot be combined until an explicit FX conversion series and base-currency policy are implemented.
- At least 31 synchronized daily closes are required; dates are inner-joined, never forward-filled.
- Weights must name every supplied symbol, be non-negative and sum to no more than 1.0. Unallocated weight is cash with zero return. If omitted, weights are equal.
- Weights are reset to target at each close (daily rebalancing).
- Completed analyses are persisted and available through `GET /api/portfolio/analyses` and `GET /api/portfolio/analyses/{analysis_id}`.

## Reported metrics

- Cumulative and annualized return
- Annualized volatility and zero-risk-free-rate Sharpe ratio
- Maximum drawdown
- Historical 95% and 99% VaR/CVaR
- Asset correlation matrix
- Parallel down 5%, 10%, 20% and up 5% stress scenarios (cash remains unchanged)
- Common observation count and date range
- Target weights, cash weight and gross exposure

## Limitations

This is risk analytics, not an event-driven portfolio backtest or an optimizer. It assumes close-to-close returns and daily rebalancing, with zero cash yield. It excludes transaction costs, taxes, spreads, slippage, market impact, dividends/corporate-action verification, liquidity, sector limits, FX conversion and asynchronous exchange calendars. The datasets are caller-supplied and remain unverified. Results do not authorize paper or live orders.
