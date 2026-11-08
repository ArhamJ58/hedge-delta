import numpy as np
import pandas as pd
import pytest

from hedge_delta import rates

PCT = 100.0
JAN_RATE, FEB_RATE, MAR_RATE = 0.50, 0.60, 0.70   # percent


@pytest.fixture
def fake_fetch(monkeypatch, tmp_path):
    def install(series_by_id):
        def fetch(sid, cache):
            if sid not in series_by_id:
                raise ValueError(f"FRED series {sid} not found")
            return series_by_id[sid]
        monkeypatch.setattr(rates, "fetch", fetch)
        return tmp_path
    return install


def monthly(values):
    return pd.Series(values, index=pd.to_datetime(["2021-01-01", "2021-02-01", "2021-03-01"]))


def test_makes_monthly_value_usable_from_following_month_for_jpy_rate(fake_fetch):
    # Arrange
    cache = fake_fetch({rates.JPY_3M: monthly([JAN_RATE, FEB_RATE, MAR_RATE])})
    # Act
    series = rates.jpy_rate(cache)
    # Assert
    assert series.index.tolist() == list(pd.to_datetime(["2021-02-01", "2021-03-01", "2021-04-01"]))
    assert series.to_numpy() == pytest.approx(np.array([JAN_RATE, FEB_RATE, MAR_RATE]) / PCT)


def test_gives_january_value_in_february_and_nothing_in_january_for_jpy_rate_on_days(fake_fetch):
    # Arrange
    cache = fake_fetch({rates.JPY_3M: monthly([JAN_RATE, FEB_RATE, MAR_RATE])})
    days = pd.DatetimeIndex(["2021-01-29", "2021-02-01", "2021-02-26", "2021-03-01"])
    # Act
    daily = rates.on_days(rates.jpy_rate(cache), days)
    # Assert
    assert np.isnan(daily.iloc[0])
    assert daily.iloc[1:].to_numpy() == pytest.approx(np.array([JAN_RATE, JAN_RATE, FEB_RATE]) / PCT)


def test_falls_back_to_call_rate_series_when_interbank_series_is_missing(fake_fetch):
    # Arrange
    cache = fake_fetch({rates.JPY_CALL: monthly([JAN_RATE, FEB_RATE, MAR_RATE])})
    # Act
    series = rates.jpy_rate(cache)
    # Assert
    assert series.iloc[0] == pytest.approx(JAN_RATE / PCT)


def test_never_uses_future_values_for_on_days():
    # Arrange
    series = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2021-01-04", "2021-01-11", "2021-01-18"]))
    days = pd.bdate_range("2021-01-01", "2021-01-22")
    # Act
    out = rates.on_days(series, days)
    # Assert
    for day, value in out.items():
        known = series[series.index <= day]
        assert (np.isnan(value) and known.empty) or value == known.iloc[-1]


def test_preserves_requested_index_for_on_days():
    # Arrange
    series = pd.Series([1.0, 2.0], index=pd.to_datetime(["2021-01-04", "2021-01-11"]))
    days = pd.DatetimeIndex(["2021-01-06", "2021-01-13"])
    # Act
    out = rates.on_days(series, days)
    # Assert
    assert out.index.equals(days) and out.tolist() == [1.0, 2.0]


def test_lags_dtb3_one_business_day_for_usd_rate(fake_fetch):
    # Arrange
    daily = pd.Series([5.0, 6.0], index=pd.to_datetime(["2021-01-08", "2021-01-11"]))   # Fri, Mon
    cache = fake_fetch({rates.USD_3M: daily})
    # Act
    series = rates.usd_rate(cache)
    # Assert
    assert series.loc["2021-01-11"] == pytest.approx(0.05)    # Friday's value lands on Monday
    assert series.loc["2021-01-12"] == pytest.approx(0.06)
