"""Price data for the fund: one CSV per symbol (date, open, high, low, close, volume).

`fetch_tradingview` is an optional helper used by the GitHub Actions backtest job; it needs the
`tvDatafeed` package and uses TradingView's anonymous (no-login) access only.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

UNIVERSE_DIR = Path(__file__).parent / "universe"
COLS = ["open", "high", "low", "close", "volume"]


def load_universe(market: str) -> list[str]:
    text = (UNIVERSE_DIR / f"{market.lower()}.txt").read_text()
    lines = [ln.split("#", 1)[0] for ln in text.splitlines()]
    return [t for ln in lines for t in ln.split()]


def clean_bars(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "date" in df.columns:
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[[c for c in COLS if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["open", "high", "low", "close"])


def load_csv_dir(folder: str | Path) -> dict[str, pd.DataFrame]:
    out = {}
    for p in sorted(Path(folder).glob("*.csv")):
        df = clean_bars(pd.read_csv(p))
        if len(df):
            out[p.stem.upper()] = df
    return out


def save_csv_dir(daily: dict[str, pd.DataFrame], folder: str | Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for sym, df in daily.items():
        df.rename_axis("date").to_csv(folder / f"{sym}.csv")


def fetch_tradingview(symbols: list[str], default_exchange: str, folder: str | Path,
                      n_bars: int = 1500) -> list[str]:
    """Download daily bars; symbols may be 'EXCHANGE:SYMBOL'. Returns the symbols that failed."""
    from tvDatafeed import Interval, TvDatafeed  # optional dependency

    tv = TvDatafeed()  # anonymous access, no credentials
    failed, got = [], {}
    for item in symbols:
        exch, sym = item.split(":", 1) if ":" in item else (default_exchange, item)
        try:
            df = tv.get_hist(symbol=sym, exchange=exch, interval=Interval.in_daily, n_bars=n_bars)
        except Exception:  # noqa: BLE001 - network or symbol errors: record and move on
            df = None
        if df is None or df.empty:
            failed.append(item)
            continue
        got[sym.upper()] = clean_bars(df.reset_index().rename(columns={"datetime": "date"}))
    save_csv_dir(got, folder)
    return failed
