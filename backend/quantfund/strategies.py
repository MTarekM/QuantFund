"""Transparent multi-timeframe swing hypothesis; outputs candidates, never orders."""
import pandas as pd

from .indicators import add_indicators


REQUIRED_FRAMES = ("15m", "4h", "1d")


def _last_valid(row: pd.Series, fields: list[str]) -> bool:
    return all(pd.notna(row.get(field)) for field in fields)


def analyze_swing_setup(frames: dict[str, pd.DataFrame]) -> dict:
    missing = [name for name in REQUIRED_FRAMES if name not in frames]
    if missing:
        return {"status": "insufficient_data", "missing_timeframes": missing, "candidate": None}

    analyzed = {name: add_indicators(frames[name]) for name in REQUIRED_FRAMES}
    required = ["EMA_20", "EMA_50", "EMA_100", "MACD", "MACD_SIGNAL", "RSI_14", "ATR_14"]
    if any(len(df) == 0 or not _last_valid(df.iloc[-1], required) for df in analyzed.values()):
        return {"status": "insufficient_history", "candidate": None}

    daily = analyzed["1d"].iloc[-1]
    four_hour = analyzed["4h"].iloc[-1]
    intraday = analyzed["15m"].iloc[-1]

    bullish_context = (
        daily.EMA_20 > daily.EMA_50 > daily.EMA_100
        and four_hour.EMA_20 > four_hour.EMA_50 > four_hour.EMA_100
    )
    bearish_context = (
        daily.EMA_20 < daily.EMA_50 < daily.EMA_100
        and four_hour.EMA_20 < four_hour.EMA_50 < four_hour.EMA_100
    )
    long_trigger = intraday.Close > intraday.EMA_20 and intraday.MACD > intraday.MACD_SIGNAL
    short_trigger = intraday.Close < intraday.EMA_20 and intraday.MACD < intraday.MACD_SIGNAL

    direction = "long_candidate" if bullish_context and long_trigger else (
        "short_candidate" if bearish_context and short_trigger else None
    )
    return {
        "status": "candidate_for_research" if direction else "no_setup",
        "candidate": direction,
        "timeframe_checks": {
            "daily_trend": "bullish" if daily.EMA_20 > daily.EMA_50 > daily.EMA_100 else (
                "bearish" if daily.EMA_20 < daily.EMA_50 < daily.EMA_100 else "mixed"
            ),
            "four_hour_trend": "bullish" if four_hour.EMA_20 > four_hour.EMA_50 > four_hour.EMA_100 else (
                "bearish" if four_hour.EMA_20 < four_hour.EMA_50 < four_hour.EMA_100 else "mixed"
            ),
            "fifteen_minute_trigger": "bullish" if long_trigger else (
                "bearish" if short_trigger else "none"
            ),
        },
        "features": {
            "15m_rsi": float(intraday.RSI_14),
            "15m_atr": float(intraday.ATR_14),
            "15m_macd_hist": float(intraday.MACD - intraday.MACD_SIGNAL),
            "15m_vwap": float(intraday.VWAP) if pd.notna(intraday.VWAP) else None,
            "15m_williams_r": float(intraday.WILLIAMS_R_14)
                if pd.notna(intraday.WILLIAMS_R_14) else None,
            "15m_bollinger_position": (
                float((intraday.Close - intraday.BB_LOWER) /
                      (intraday.BB_UPPER - intraday.BB_LOWER))
                if pd.notna(intraday.BB_UPPER) and intraday.BB_UPPER != intraday.BB_LOWER
                else None
            ),
        },
        "warning": "Research hypothesis only. Not validated, not a trade instruction, and not eligible for paper orders without separate data and risk approval.",
    }
