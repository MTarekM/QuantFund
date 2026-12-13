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

Every bar timestamp must carry an explicit timezone offset (for example `Z` or `+02:00`); naive timestamps are rejected rather than silently assumed to be UTC. Accepted timestamps are normalized to UTC.

The service uses the existing causal callback contract: each decision receives only bars through that decision timestamp. Signals are evaluated at bar close and the backtester enters no earlier than the next bar open. Each fold has independent initial equity and returns are not compounded.

An optional `holdout_size` field reserves the final chronological bars as a single untouched holdout. When supplied, the service reports development walk-forward results separately from the final holdout result. The strategy ID, version and parameters must be fixed before inspecting holdout results; do not tune against the holdout. The development training window must contain at least 100 bars and leave at least one development test bar.

The response compares mean fold return with (1) a simple, fully invested, long-only buy-and-hold reference over the same test folds, net of configured round-trip fee/slippage assumptions, and (2) a flat zero-return reference. This buy-and-hold comparator is not risk-matched and is not a substitute for a portfolio benchmark.

Every evaluation (including the holdout split size, when used) is saved to the experiment registry with strategy ID/version, resolved parameters, data fingerprint, walk-forward settings, results and trade ledger. Re-run a registered-strategy experiment with `POST /api/experiments/{experiment_id}/replay`; the endpoint requires the exact persisted dataset fingerprint and unchanged strategy version, rejects a known code-version mismatch, reports whether code version is verifiable, and records the original experiment as its parent. Set `QUANTFUND_CODE_VERSION` to an immutable commit SHA in deployments for stronger replay guarantees. User-supplied bars remain `unverified_user_supplied`; caller-supplied provider labels are not proof of provenance. This endpoint does not submit or authorize paper orders.


## Persist and reuse a dataset

- `POST /api/datasets` validates and persists caller-supplied JSON OHLCV bars, manifest, quality assessment and SHA-256 fingerprint.
- `POST /api/datasets/csv?market=EGX&symbol=COMI&timeframe=15m&timezone_name=Africa%2FCairo` imports a CSV export. Column names are case-insensitive; required fields are timestamp/date, open, high, low, close and volume. Offset-aware timestamps are normalized directly; naive timestamps require an explicit IANA `timezone_name`. The original declared source timezone is retained in the dataset manifest, alongside normalized UTC timestamps.
- `GET /api/datasets` and `GET /api/datasets/{dataset_id}` list dataset metadata.
- `GET /api/datasets/{dataset_id}/bars` retrieves stored bars.

Stored user-supplied datasets remain unverified and cannot pass the paper-order provenance gate. Single-strategy evaluations and full sweeps can accept either `dataset_id` or inline `bars`; the two inputs are mutually exclusive, and market/symbol/timeframe metadata must match the stored dataset.

## Run a full registered-strategy sweep

`POST /api/strategy-sweep` evaluates every registered strategy on the same symbol, timeframe, chronological development folds and optional untouched holdout. Optional per-strategy overrides are supplied under `strategy_parameters`, keyed by registered strategy ID. Unknown strategy groups are rejected.

The endpoint computes all strategy results before writing and persists one experiment per strategy in a single SQLite transaction, linked by a shared `research_batch_id`; a failed batch is not partially committed. Retrieve a completed batch with `GET /api/strategy-sweeps/{research_batch_id}`. Existing SQLite experiment tables are upgraded with a batch-ID column and index on startup. It returns comparable out-of-sample and benchmark summaries but deliberately does not rank or automatically select a winner. Evaluating several strategies on the same historical sample creates multiple-testing and selection bias; any candidate chosen from development results requires a separately preserved, pre-registered holdout confirmation.
