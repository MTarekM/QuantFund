# Strategy evaluation API

## List registered strategies

`GET /api/strategies` returns the in-code allowlist, versions, descriptions and default parameter schemas.

## Run a walk-forward evaluation

`POST /api/strategy-evaluations` accepts:
- `market`: `EGX` or `US`
- `symbol`: market symbol
- `timeframe`: `15m`, `4h` or `1d`
- `strategy_id`: registered strategy ID
- `strategy_parameters`: optional validated strategy overrides
- `train_size`: at least 100 bars for the current registry
- `test_size`: positive number of bars per test fold
- `step_size`: optional positive fold step; defaults to test size
- `backtest_parameters`: optional fee, slippage, sizing and bracket parameters
- `bars`: timestamped OHLCV list

The service uses the existing causal callback contract: each decision receives only bars through that decision timestamp. Signals are evaluated at bar close and the backtester enters no earlier than the next bar open. Each fold has independent initial equity and returns are not compounded.

The response compares mean fold return with (1) a simple, fully invested, long-only buy-and-hold reference over the same test folds, net of configured round-trip fee/slippage assumptions, and (2) a flat zero-return reference. This buy-and-hold comparator is not risk-matched and is not a substitute for a portfolio benchmark.

Every evaluation is saved to the experiment registry with strategy ID/version, resolved parameters, data fingerprint, walk-forward settings, results and trade ledger. User-supplied bars remain `unverified_user_supplied`; caller-supplied provider labels are not proof of provenance. This endpoint does not submit or authorize paper orders.
