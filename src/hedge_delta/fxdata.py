"""USD/JPY daily close (17:00 New York) and daily realised variance from HistData M1 files."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .fx_files import histdata_to_utc

NEW_YORK = "America/New_York"
MIN_BARS = 200
RV_SAMPLE = "5min"


def read_histdata_m1(path: Path) -> pd.Series:
    """One HistData zip -> M1 close prices indexed by bar OPEN time in UTC."""
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        frame = pd.read_csv(io.BytesIO(archive.read(name)), sep=";", header=None,
                            names=["stamp", "open", "high", "low", "close", "volume"])
    local = pd.to_datetime(frame["stamp"], format="%Y%m%d %H%M%S")
    return pd.Series(frame["close"].to_numpy(float), index=pd.DatetimeIndex(histdata_to_utc(local)), name="close")


def align_weeks(m1: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Snap each trading week onto the real market clock.

    HistData's timezone convention is not stable over 2005-2026 (fixed EST in some years,
    New York or European summer time in others). The FX week opens at 17:00 New York on
    Sunday and closes at 17:00 on Friday, so each week is shifted by the whole number of
    hours that puts its first bar at the Sunday open (or, if Sunday is missing, its last
    bar at the Friday close). Returns the corrected series and the shift per week in hours.
    """
    m1 = m1[~m1.index.duplicated(keep="last")].sort_index()
    close_ny = (m1.index + pd.Timedelta(minutes=1)).tz_convert(NEW_YORK)
    session = (close_ny - pd.Timedelta(1, "ns") + pd.Timedelta(hours=7)).tz_localize(None)
    week = session.to_period("W-FRI")
    stamps = pd.Series(close_ny, index=m1.index)
    first = stamps.groupby(week).min()
    last = stamps.groupby(week).max()
    shifts = {}
    for wk in first.index:
        friday = pd.Timestamp(wk.end_time.date())
        sunday_open = (friday - pd.Timedelta(days=5)).tz_localize(NEW_YORK) + pd.Timedelta(hours=17)
        friday_close = friday.tz_localize(NEW_YORK) + pd.Timedelta(hours=17)
        off = (first[wk] - sunday_open) / pd.Timedelta(hours=1)
        if abs(off) > 2.5:
            off = (last[wk] - friday_close) / pd.Timedelta(hours=1)
        shifts[wk] = int(round(off)) if abs(off) <= 2.5 else 0
    shift = pd.Series(shifts)
    hours = pd.Series(week, index=m1.index).map(shift).fillna(0).to_numpy()
    fixed = pd.Series(m1.to_numpy(), index=m1.index - pd.to_timedelta(hours, unit="h"), name="close")
    return fixed[~fixed.index.duplicated(keep="last")].sort_index(), shift


def trading_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """FX trading day label: the NY calendar date of the 17:00 close that ends the session."""
    ny = index.tz_convert(NEW_YORK)
    return (ny + pd.Timedelta(hours=7)).normalize().tz_localize(None)


def daily_from_m1(m1: pd.Series) -> pd.DataFrame:
    """Daily close at 17:00 NY, realised variance from 5-minute log returns, bar count."""
    m1 = m1[~m1.index.duplicated(keep="last")].sort_index()
    close_time = m1.index + pd.Timedelta(minutes=1)          # label each bar by its close
    bars = pd.Series(m1.to_numpy(), index=close_time)
    day = trading_day(bars.index - pd.Timedelta(1, "ns"))   # a bar closing at 17:00 belongs to that session
    frame = pd.DataFrame({"px": bars.to_numpy(), "day": day}, index=bars.index)

    close = frame.groupby("day")["px"].last()
    count = frame.groupby("day")["px"].size()

    five = bars.resample(RV_SAMPLE, label="right", closed="right").last().dropna()
    r = np.log(five).diff()
    r_day = trading_day(r.index - pd.Timedelta(1, "ns"))
    same = pd.Series(r_day, index=r.index) == pd.Series(r_day, index=r.index).shift(1)
    r = r[same.to_numpy()]                                    # no return across session breaks
    rv = (r**2).groupby(trading_day(r.index - pd.Timedelta(1, "ns"))).sum()

    out = pd.DataFrame({"close": close, "bars": count}).join(rv.rename("rv"))
    out.loc[out["bars"] < MIN_BARS, "rv"] = np.nan
    out = out[out.index.dayofweek < 5]                        # Mon-Fri sessions only
    out.index.name = "date"
    return out


def build_daily(zips: list[Path]) -> pd.DataFrame:
    parts = []
    for z in sorted(zips):
        fixed, _ = align_weeks(read_histdata_m1(Path(z)))
        parts.append(daily_from_m1(fixed))
    daily = pd.concat(parts)
    # A session split across two yearly files: keep the row with more bars.
    daily = daily.sort_values("bars").groupby(level=0).last().sort_index()
    return daily
