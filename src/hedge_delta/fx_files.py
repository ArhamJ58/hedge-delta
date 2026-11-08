"""Importers for manually downloaded FX history files (no free API with long history).

HistData.com (free, M1 bars, back to 2000):
  https://www.histdata.com/download-free-forex-data/?/ascii/1-minute-bar-quotes
  Line format:  20251003 165900;147.401;147.405;147.380;147.390;0
  Timestamps are EST without daylight saving (always UTC-5).

Dukascopy (free, via the dukascopy-node CLI, needs Node.js):
  npx dukascopy-node -i usdjpy -from 2022-01-01 -to 2026-10-31 -t m1 -f csv
  Columns: timestamp (unix ms, UTC), open, high, low, close[, volume]
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from .series import bars_to_hourly

MINUTE = pd.Timedelta(minutes=1)
HISTDATA_UTC_OFFSET = pd.Timedelta(hours=5)  # EST fixed, no DST


def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            name = next((n for n in names if n.lower().endswith(".csv")), None) or \
                next(n for n in names if n.lower().endswith(".txt"))
            return archive.read(name).decode()
    return path.read_text()


def parse_histdata(text: str) -> pd.DataFrame:
    frame = pd.read_csv(io.StringIO(text), sep=";", header=None,
                        names=["stamp", "open", "high", "low", "close", "volume"])
    local = pd.to_datetime(frame["stamp"], format="%Y%m%d %H%M%S")
    return bars_to_hourly(histdata_to_utc(local), frame["close"], MINUTE)


def histdata_to_utc(local: pd.Series) -> pd.Series:
    """HistData stamps are documented as EST without DST (UTC-5).

    Checked against Dukascopy (UTC) and the 17:00 NY Friday close for 2021-2026: the files
    are UTC-5 in European winter but UTC-4 while European summer time is in force (last
    Sunday of March to last Sunday of October). A fixed +5h puts every summer price one
    hour late, which would leak the first Monday hour into the Friday close.
    """
    utc = (local + HISTDATA_UTC_OFFSET).dt.tz_localize("UTC")
    london = utc.dt.tz_convert("Europe/London").dt.tz_localize(None)
    summer = (london - utc.dt.tz_localize(None)) > pd.Timedelta(0)
    return utc - pd.to_timedelta(summer.astype(int), unit="h")


def parse_dukascopy(text: str, bar_minutes: int = 1) -> pd.DataFrame:
    frame = pd.read_csv(io.StringIO(text))
    open_time = pd.to_datetime(frame["timestamp"].astype("int64"), unit="ms", utc=True)
    return bars_to_hourly(open_time, frame["close"], pd.Timedelta(minutes=bar_minutes))


def import_files(paths: list[Path], fmt: str, bar_minutes: int = 1) -> pd.DataFrame:
    frames = []
    for path in paths:
        text = _read_text(Path(path))
        if fmt == "histdata":
            frames.append(parse_histdata(text))
        elif fmt == "dukascopy":
            frames.append(parse_dukascopy(text, bar_minutes))
        else:
            raise ValueError(f"Unknown FX file format: {fmt}")
    combined = pd.concat(frames).sort_index()
    return combined[~combined.index.duplicated(keep="last")]
