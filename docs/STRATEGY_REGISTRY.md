# Strategy registry

The in-code `StrategyRegistry` is an allowlist of reviewed, versioned implementations. It deliberately does not evaluate client-supplied Python, serialized code, or arbitrary expressions.

## Initial strategies

| ID | Version | Signal thesis |
|---|---|---|
| `ema_momentum` | 1.0.0 | EMA 20/50/100 alignment with MACD confirmation |
| `trend_pullback` | 1.0.0 | EMA 50/100 trend plus EMA 20 reclaim and RSI guardrails |
| `volatility_breakout` | 1.0.0 | Close breaks the prior rolling high/low with EMA 50 alignment |

Signals are close-of-bar research signals: -1, 0 or +1. The existing backtester fills no earlier than the next bar open. Each callback receives only the historical prefix ending at its decision bar, making the registry compatible with the expanding-window walk-forward evaluator.

## Parameters and reproducibility

Strategy IDs and versions are explicit. Parameter overrides are validated against each strategy's allowlist; volatility breakout lookback is constrained to 5–100 bars. Record the strategy ID, exact version and resolved parameters in every experiment. Changing strategy logic requires a version increment and new validation.

## Limitations

These are baseline hypotheses, not optimized or validated profitable strategies. No EGX/US exchange-specific costs, liquidity, corporate actions, survivorship controls, or market data provenance are supplied by this registry. Signals must not be treated as orders. Paper order submission remains separately disabled until trusted market data provenance is implemented.
