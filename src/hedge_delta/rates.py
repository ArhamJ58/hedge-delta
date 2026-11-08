"""Interest rates from FRED (fredgraph.csv, no API key). Lags follow PREREGISTRATION.md."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from .http import get_bytes

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
USD_3M = "DTB3"                  # daily, % (discount basis), published next day
JPY_3M = "IR3TIB01JPM156N"       # monthly average, %, OECD
JPY_CALL = "IRSTCI01JPM156N"     # monthly, %, fallback
UST_10Y = "DGS10"                # daily, %


def fetch(sid: str, cache: Path) -> pd.Series:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{sid}.csv"
    if not path.exists():
        body = get_bytes(FRED_URL.format(sid=sid))
        if body is None:
            raise ValueError(f"FRED series {sid} not found")
        path.write_bytes(body)
    frame = pd.read_csv(path)
    date_col = frame.columns[0]
    s = pd.to_numeric(frame.iloc[:, 1], errors="coerce")
    return pd.Series(s.to_numpy(), index=pd.to_datetime(frame[date_col]), name=sid).dropna()


def usd_rate(cache: Path) -> pd.Series:
    """Decimal, lagged one business day."""
    s = fetch(USD_3M, cache) / 100
    return s.shift(1, freq="B")


def jpy_rate(cache: Path) -> pd.Series:
    """Decimal. Monthly value for month m is used from the first day of month m+1."""
    try:
        s = fetch(JPY_3M, cache)
    except Exception:
        s = fetch(JPY_CALL, cache)
    s = s / 100
    s.index = s.index + pd.offsets.MonthBegin(1)
    return s


def on_days(series: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Last known value on or before each day (never forward-looking)."""
    s = series.sort_index()
    return s.reindex(s.index.union(index)).ffill().reindex(index)
