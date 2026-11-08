"""Normalised price series: one hourly close per row, indexed by bar close time in UTC.

Close-time labels mean "the price at 17:00" is the row labelled 17:00.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HOUR = pd.Timedelta(hours=1)
CLOSE = "close"
VOLUME = "volume"


def bars_to_hourly(open_time: pd.Series, close: pd.Series, bar_length: pd.Timedelta,
                   volume: pd.Series | None = None) -> pd.DataFrame:
    """Convert bars of length <= 1h (labelled by open time) to hourly bars labelled by close time.

    Each hourly row holds the last close inside (t-1h, t] and the summed volume.
    """
    if bar_length > HOUR:
        raise ValueError("bars longer than one hour cannot be resampled to hourly")
    ts = pd.to_datetime(open_time, utc=True) + bar_length
    frame = pd.DataFrame({CLOSE: pd.to_numeric(close, errors="coerce").to_numpy()}, index=ts)
    frame[VOLUME] = pd.to_numeric(volume, errors="coerce").to_numpy() if volume is not None else 0.0
    frame = frame[frame[CLOSE] > 0].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    hourly = frame.resample("1h", label="right", closed="right").agg({CLOSE: "last", VOLUME: "sum"})
    hourly = hourly.dropna(subset=[CLOSE])
    hourly = hourly[hourly.index <= pd.Timestamp.now(tz="UTC")]  # drop the still-open current bar
    hourly.index.name = "ts"
    return hourly


def save_series(frame: pd.DataFrame, series_dir: Path, name: str, merge: bool = True) -> Path:
    """Write a normalised series; when merging, new rows win over old ones."""
    series_dir.mkdir(parents=True, exist_ok=True)
    path = series_dir / f"{name}.parquet"
    if merge and path.exists():
        old = pd.read_parquet(path)
        frame = pd.concat([old, frame])
        frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.sort_index()
    frame.to_parquet(path)
    return path


def load_series(series_dir: Path, name: str) -> pd.DataFrame:
    path = series_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Download or import the {name} series first (see README, step 2)."
        )
    frame = pd.read_parquet(path)
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize("UTC")
    return frame.sort_index()


def price_at(series: pd.Series, times: pd.Series | pd.DatetimeIndex, tolerance: pd.Timedelta) -> pd.Series:
    """Last known price at or before each time, no older than `tolerance`."""
    times_index = pd.DatetimeIndex(times)
    clean = series.dropna()
    clean = clean[~clean.index.duplicated(keep="last")].sort_index()
    values = clean.reindex(times_index, method="ffill", tolerance=tolerance)
    return pd.Series(values.to_numpy(), index=times_index)
