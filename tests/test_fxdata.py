import numpy as np
import pandas as pd
import pytest

from hedge_delta import fxdata

NY = "America/New_York"
MINUTE = pd.Timedelta(minutes=1)
WINTER_DAY, SUMMER_DAY = "2024-01-09", "2024-07-09"     # Tuesdays
LAST_BEFORE, AT_BOUNDARY, NEXT_SESSION = 100.0, 101.0, 102.0
PRICE_PRE = 99.0
LATE_HOURS = 1


def ny_open(day, hhmm):
    """UTC timestamp of the M1 bar that OPENS at the given New York wall-clock time."""
    return pd.Timestamp(f"{day} {hhmm}", tz=NY).tz_convert("UTC")


def m1(day, bars):
    return pd.Series([p for _, p in bars], index=pd.DatetimeIndex([ny_open(day, t) for t, _ in bars]))


@pytest.mark.parametrize("day", [WINTER_DAY, SUMMER_DAY], ids=["winter", "summer"])
def test_takes_last_bar_before_five_pm_new_york_as_close_and_excludes_next_session(day):
    # Arrange
    series = m1(day, [("16:56", PRICE_PRE), ("16:57", PRICE_PRE), ("16:58", LAST_BEFORE),
                      ("17:00", NEXT_SESSION), ("17:01", NEXT_SESSION)])
    # Act
    daily = fxdata.daily_from_m1(series)
    # Assert
    assert daily.loc[pd.Timestamp(day), "close"] == pytest.approx(LAST_BEFORE)
    assert daily.loc[pd.Timestamp(day), "bars"] == 3


@pytest.mark.parametrize("day", [WINTER_DAY, SUMMER_DAY], ids=["winter", "summer"])
def test_includes_bar_closing_exactly_at_five_pm_new_york_in_that_days_close(day):
    # Arrange
    series = m1(day, [("16:57", PRICE_PRE), ("16:58", LAST_BEFORE), ("16:59", AT_BOUNDARY),
                      ("17:00", NEXT_SESSION)])
    # Act
    daily = fxdata.daily_from_m1(series)
    # Assert
    assert daily.loc[pd.Timestamp(day), "close"] == pytest.approx(AT_BOUNDARY)


def test_starts_new_trading_day_at_five_pm_new_york_across_dst_for_trading_day_labels():
    # Arrange
    stamps = pd.DatetimeIndex([ny_open(WINTER_DAY, "16:30") + MINUTE, ny_open(WINTER_DAY, "17:30") + MINUTE,
                               ny_open(SUMMER_DAY, "16:30") + MINUTE, ny_open(SUMMER_DAY, "17:30") + MINUTE])
    # Act
    labels = fxdata.trading_day(stamps)
    # Assert
    expected = pd.DatetimeIndex([WINTER_DAY, "2024-01-10", SUMMER_DAY, "2024-07-10"])
    assert labels.equals(expected)


def test_keeps_close_but_drops_rv_for_day_with_fewer_than_min_bars():
    # Arrange
    series = m1(WINTER_DAY, [("16:55", PRICE_PRE), ("16:56", LAST_BEFORE), ("16:57", PRICE_PRE)])
    # Act
    daily = fxdata.daily_from_m1(series)
    # Assert
    row = daily.loc[pd.Timestamp(WINTER_DAY)]
    assert row["close"] == pytest.approx(PRICE_PRE) and np.isnan(row["rv"])


def week_bars(sunday, late_hours):
    """One FX week of sparse M1 bars whose stamps are `late_hours` later than the true NY clock."""
    late = pd.Timedelta(hours=late_hours)
    times = ["17:00", "23:00"]
    stamps = [pd.Timestamp(f"{sunday} {t}", tz=NY) for t in times]
    for offset, hhmm in ((1, "12:00"), (3, "12:00"), (5, "15:00")):
        stamps.append(pd.Timestamp(f"{sunday} {hhmm}", tz=NY) + pd.Timedelta(days=offset))
    index = pd.DatetimeIndex([s.tz_convert("UTC") + late for s in stamps])
    return pd.Series(np.arange(len(stamps), dtype=float) + 100.0, index=index), stamps


@pytest.mark.parametrize("sunday", ["2024-07-07", "2024-01-07"], ids=["summer", "winter"])
def test_shifts_week_back_one_hour_when_sunday_open_is_one_hour_late(sunday):
    # Arrange
    raw, true_times = week_bars(sunday, LATE_HOURS)
    # Act
    fixed, shift = fxdata.align_weeks(raw)
    # Assert
    assert shift.iloc[0] == LATE_HOURS
    expected = pd.DatetimeIndex([t.tz_convert("UTC") for t in true_times])
    assert fixed.index.equals(expected)
    assert fixed.iloc[0] == raw.iloc[0]
    assert fixed.index[0].tz_convert(NY).strftime("%a %H:%M") == "Sun 17:00"


@pytest.mark.parametrize("sunday", ["2024-07-07", "2024-01-07"], ids=["summer", "winter"])
def test_leaves_timestamps_unchanged_when_week_is_already_aligned(sunday):
    # Arrange
    raw, _ = week_bars(sunday, 0)
    # Act
    fixed, shift = fxdata.align_weeks(raw)
    # Assert
    assert shift.iloc[0] == 0 and fixed.index.equals(raw.index)


def test_shifts_weeks_independently_when_offsets_differ():
    # Arrange
    late_week, _ = week_bars("2024-01-07", LATE_HOURS)
    ok_week, _ = week_bars("2024-01-14", 0)
    # Act
    _, shift = fxdata.align_weeks(pd.concat([late_week, ok_week]))
    # Assert
    assert shift.tolist() == [LATE_HOURS, 0]
