# Walk-forward validation

The programmatic evaluator in `quantfund.walk_forward.walk_forward_backtest` runs chronological expanding-window test folds.

## Causal signal contract

The evaluator does not accept a precomputed full-sample signal column. Instead, it calls a strategy-supplied function once per decision bar. The function receives a copy of the dataset ending at that bar and must return an integer signal of -1, 0 or +1 for that final bar.

For each fold:
1. The initial training history ends immediately before the test window.
2. The final training bar is retained as a context row. Its close-time signal may enter at the first test bar's open.
3. Each subsequent signal is calculated using only bars available through that decision bar.
4. The existing backtester applies next-open fills, costs and conservative stop/target handling to the fold's test bars.

This prevents the evaluator from accidentally passing future bars into the strategy callback. It cannot prove that a callback is causal internally: callbacks must not access external future data, globally fitted transformations, or parameters selected using later folds.

## Fold accounting

Each fold starts with independent initial equity. The evaluator reports each fold separately, plus mean and median fold returns and aggregate trade win rate. It does not stitch folds into a continuous portfolio or compound the fold returns. Use the fold results for robustness comparison, not as a simulated live equity curve.

## API and deployment status

This is currently a Python research API, not an HTTP endpoint. Strategy callbacks are intentionally not accepted as serialized client input. A future strategy registry should provide versioned, reviewed implementations before exposing walk-forward runs through the API or scheduling them.

Walk-forward validation is not a substitute for a final untouched holdout. Freeze strategy logic and parameters before running that holdout, and account for multiple testing, market regimes, survivorship bias, corporate actions, exchange calendars, liquidity, taxes, spreads and realistic execution costs. Market data supplied by a caller remains unverified.
