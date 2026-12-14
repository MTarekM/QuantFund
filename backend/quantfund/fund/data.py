"""Price data for the fund: one CSV per symbol (date, open, high, low, close, volume).

`fetch_tradingview` is an optional helper used by the GitHub Actions backtest job; it needs the
`websocket-client` package and uses TradingView's anonymous (no-login) access only.
"""
from __future__ import annotations

import json
import random
import re
import string
import time
from pathlib import Path

import pandas as pd

UNIVERSE_DIR = Path(__file__).parent / "universe"
COLS = ["open", "high", "low", "close", "volume"]
_TV_URL = "wss://data.tradingview.com/socket.io/websocket"
_FRAME = re.compile(r"~m~(\d+)~m~")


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


def _frame(func: str, params: list) -> str:
    body = json.dumps({"m": func, "p": params}, separators=(",", ":"))
    return f"~m~{len(body)}~m~{body}"


def _split_frames(raw: str) -> list[str]:
    out, i = [], 0
    while True:
        m = _FRAME.search(raw, i)
        if not m:
            return out
        n = int(m.group(1))
        out.append(raw[m.end():m.end() + n])
        i = m.end() + n


def _tv_daily(ws, symbol: str, n_bars: int, timeout: float = 20.0) -> pd.DataFrame:
    """Read one symbol's daily bars over an open TradingView chart websocket (no login)."""
    sid = "cs_" + "".join(random.choices(string.ascii_lowercase, k=12))
    for func, params in (("set_auth_token", ["unauthorized_user_token"]),
                         ("chart_create_session", [sid, ""]),
                         ("resolve_symbol", [sid, "sym_1", "=" + json.dumps(
                             {"symbol": symbol, "adjustment": "splits", "session": "regular"})]),
                         ("create_series", [sid, "s1", "s1", "sym_1", "1D", n_bars])):
        ws.send(_frame(func, params))
    rows, t0 = [], time.time()
    while time.time() - t0 < timeout:
        raw = ws.recv()
        for f in _split_frames(raw):
            if f.startswith("~h~"):
                ws.send(f"~m~{len(f)}~m~{f}")  # heartbeat echo
                continue
            try:
                msg = json.loads(f)
            except ValueError:
                continue
            kind = msg.get("m")
            if kind in ("timescale_update", "du"):
                series = msg["p"][1].get("s1", {}).get("s", [])
                rows += [b["v"][:6] for b in series if len(b.get("v", [])) >= 6]
            elif kind in ("symbol_error", "series_error", "critical_error"):
                return pd.DataFrame()
            elif kind == "series_completed":
                ws.send(_frame("chart_delete_session", [sid]))
                df = pd.DataFrame(rows, columns=["date", *COLS])
                df["date"] = pd.to_datetime(df["date"], unit="s")
                return clean_bars(df)
    return pd.DataFrame()


def fetch_tradingview(symbols: list[str], default_exchange: str, folder: str | Path,
                      n_bars: int = 1500) -> list[str]:
    """Download daily bars; symbols may be 'EXCHANGE:SYMBOL'. Returns the symbols that failed.

    Uses TradingView's public chart websocket anonymously: no account, no credentials.
    Needs the `websocket-client` package.
    """
    import websocket  # optional dependency (websocket-client)

    ws = websocket.create_connection(_TV_URL, header=["Origin: https://www.tradingview.com"],
                                     timeout=20)
    failed, got = [], {}
    try:
        for item in symbols:
            exch, sym = item.split(":", 1) if ":" in item else (default_exchange, item)
            try:
                df = _tv_daily(ws, f"{exch}:{sym}", n_bars)
            except Exception:  # noqa: BLE001 - record and reconnect on any network error
                df = pd.DataFrame()
                ws = websocket.create_connection(
                    _TV_URL, header=["Origin: https://www.tradingview.com"], timeout=20)
            if df.empty:
                failed.append(item)
            else:
                got[sym.upper()] = df
    finally:
        ws.close()
    save_csv_dir(got, folder)
    return failed
