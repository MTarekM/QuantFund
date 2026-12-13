"""Reviewed, versioned strategy definitions with causal single-bar signal callbacks."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import pandas as pd

from .indicators import add_indicators, validate_ohlcv

SignalFunction = Callable[[pd.DataFrame, dict], int]


@dataclass(frozen=True)
class StrategyDefinition:
    strategy_id: str
    version: str
    name: str
    description: str
    parameters: dict
    signal_function: SignalFunction

    def public_metadata(self) -> dict:
        return {
            "strategy_id": self.strategy_id,
            "version": self.version,
            "name": self.name,
            "description": self.description,
            "default_parameters": dict(self.parameters),
            "signal_contract": "Return -1, 0 or +1 for the final bar using only the supplied history.",
        }


def _ema_momentum(history: pd.DataFrame, parameters: dict) -> int:
    if len(history) < 100:
        return 0
    row = add_indicators(history).iloc[-1]
    if row.EMA_20 > row.EMA_50 > row.EMA_100 and row.MACD > row.MACD_SIGNAL:
        return 1
    if row.EMA_20 < row.EMA_50 < row.EMA_100 and row.MACD < row.MACD_SIGNAL:
        return -1
    return 0


def _trend_pullback(history: pd.DataFrame, parameters: dict) -> int:
    if len(history) < 100:
        return 0
    frame = add_indicators(history)
    previous, current = frame.iloc[-2], frame.iloc[-1]
    long_trend = current.EMA_50 > current.EMA_100
    short_trend = current.EMA_50 < current.EMA_100
    long_reclaim = previous.Close <= previous.EMA_20 and current.Close > current.EMA_20
    short_reclaim = previous.Close >= previous.EMA_20 and current.Close < current.EMA_20
    if long_trend and long_reclaim and 40 <= current.RSI_14 <= 65:
        return 1
    if short_trend and short_reclaim and 35 <= current.RSI_14 <= 60:
        return -1
    return 0


def _volatility_breakout(history: pd.DataFrame, parameters: dict) -> int:
    lookback = parameters["lookback"]
    if len(history) < max(lookback + 1, 50):
        return 0
    close = float(history.Close.iloc[-1])
    prior = history.iloc[-lookback - 1:-1]
    prior_high = float(prior.High.max())
    prior_low = float(prior.Low.min())
    ema50 = float(history.Close.ewm(span=50, adjust=False, min_periods=50).mean().iloc[-1])
    if close > prior_high and close > ema50:
        return 1
    if close < prior_low and close < ema50:
        return -1
    return 0


class StrategyRegistry:
    """In-code allowlist of reviewed strategies; no client-supplied executable code."""

    def __init__(self):
        definitions = (
            StrategyDefinition(
                "ema_momentum", "1.0.0", "EMA momentum",
                "Trend alignment across EMA 20/50/100 confirmed by MACD direction.",
                {}, _ema_momentum,
            ),
            StrategyDefinition(
                "trend_pullback", "1.0.0", "Trend pullback",
                "EMA 50/100 trend with a close reclaim of EMA 20 and RSI guardrails.",
                {}, _trend_pullback,
            ),
            StrategyDefinition(
                "volatility_breakout", "1.0.0", "Volatility breakout",
                "Close breaks the prior rolling high/low while aligned with EMA 50.",
                {"lookback": 20}, _volatility_breakout,
            ),
        )
        self._definitions = {item.strategy_id: item for item in definitions}

    def list(self) -> list[dict]:
        return [item.public_metadata() for item in self._definitions.values()]

    def get(self, strategy_id: str) -> StrategyDefinition:
        try:
            return self._definitions[strategy_id]
        except KeyError as exc:
            raise KeyError(f"Unknown strategy: {strategy_id}") from exc

    def resolve_parameters(self, strategy_id: str, parameters: dict | None = None) -> dict:
        definition = self.get(strategy_id)
        supplied = {} if parameters is None else parameters
        if not isinstance(supplied, dict):
            raise ValueError("Strategy parameters must be an object")
        unknown = set(supplied) - set(definition.parameters)
        if unknown:
            raise ValueError(f"Unknown strategy parameters: {sorted(unknown)}")
        resolved = {**definition.parameters, **supplied}
        if strategy_id == "volatility_breakout":
            lookback = resolved["lookback"]
            if isinstance(lookback, bool) or not isinstance(lookback, int) or not 5 <= lookback <= 100:
                raise ValueError("lookback must be an integer between 5 and 100")
        for value in resolved.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Strategy parameters must be finite numeric values")
        return resolved

    def signal(self, strategy_id: str, history: pd.DataFrame,
               parameters: dict | None = None) -> int:
        validate_ohlcv(history)
        resolved = self.resolve_parameters(strategy_id, parameters)
        signal = self.get(strategy_id).signal_function(history.copy(), resolved)
        if isinstance(signal, bool) or signal not in (-1, 0, 1):
            raise ValueError("Strategy callback returned an invalid signal")
        return int(signal)

    def callback(self, strategy_id: str, parameters: dict | None = None) -> SignalFunction:
        """Return a walk-forward-compatible callback; each invocation sees past bars only."""
        resolved = self.resolve_parameters(strategy_id, parameters)
        definition = self.get(strategy_id)

        def evaluate(history: pd.DataFrame) -> int:
            validate_ohlcv(history)
            return int(definition.signal_function(history.copy(), resolved))

        return evaluate
