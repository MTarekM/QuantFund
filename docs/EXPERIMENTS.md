# Experiment registry

Every call to `POST /api/experiments` runs the existing OHLCV backtester and stores the complete result with a reproducibility record.

## Required request fields

- `market`: `EGX` or `US`
- `symbol`: instrument identifier
- `timeframe`: `15m`, `4h` or `1d`
- `strategy` and `strategy_version`: explicit strategy identity
- `bars`: chronological OHLCV rows with a `timestamp`
- `parameters`: optional allow-listed backtest parameters

Optional `dataset_id` and `provider` values are descriptive labels supplied by the caller. They are not proof of source identity, licence, completeness or adjustment correctness.

## Stored metadata

Each immutable experiment record includes:
- unique experiment ID and UTC creation time;
- market, symbol, timeframe, strategy and strategy version;
- canonical backtest parameters;
- SHA-256 fingerprint of ordered UTC timestamps and OHLCV values;
- optional caller-provided dataset and provider labels;
- code version from `QUANTFUND_CODE_VERSION`, or `unknown` if not set;
- performance metrics, full trade ledger and original backtest result;
- explicit `unverified_user_supplied` provenance and `execution_authority: none`.

The fingerprint changes when the ordered timestamps or OHLCV values change. It is an integrity identifier, not a digital signature or proof that the underlying market data is authentic.

## API

- `POST /api/experiments` — run and persist an experiment.
- `GET /api/experiments?limit=100` — list recent experiments (limit 1–500).
- `GET /api/experiments/{experiment_id}` — retrieve one experiment.

Example request shape:

```json
{
  "market": "US",
  "symbol": "AAPL",
  "timeframe": "4h",
  "strategy": "ema_momentum",
  "strategy_version": "1.0.0",
  "dataset_id": "vendor-export-2025-01",
  "provider": "user_upload",
  "parameters": {
    "risk_fraction": 0.005,
    "fee_bps": 5,
    "slippage_bps": 5
  },
  "bars": [
    {
      "timestamp": "2025-01-02T14:30:00Z",
      "Open": 100,
      "High": 102,
      "Low": 99,
      "Close": 101,
      "Volume": 1000
    }
  ]
}
```

The example contains one bar and is illustrative only; the backtester needs enough chronological data to generate meaningful trades. This endpoint does not place orders. The experiment registry does not make a backtest statistically valid: chronological walk-forward evaluation, holdout discipline, exchange-specific costs and validated market data remain separate work.
