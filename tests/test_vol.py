import numpy as np
import pandas as pd
import pytest

from hedge_delta import vol

SEED = 99
N_DAYS = 700
PERTURB_AFTER = 500
SHOCK = 5.0
ANN = 252
FLOOR, CAP = 0.05, 0.25
TARGET_VOL = 0.10
WINDOW = 63
CONST_RV = 4e-5
SIGMA_TOL = 0.02


def rv_series(seed=SEED):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2018-01-01", periods=N_DAYS)
    return pd.Series(CONST_RV * np.exp(rng.normal(0, 0.4, N_DAYS)), index=index)


def test_leaves_forecasts_up_to_t_unchanged_when_later_rv_is_perturbed():
    # Arrange
    rv = rv_series()
    shocked = rv.copy()
    shocked.iloc[PERTURB_AFTER + 1:] *= SHOCK
    # Act
    base, changed = vol.har_forecast(rv), vol.har_forecast(shocked)
    # Assert
    pd.testing.assert_series_equal(base.iloc[:PERTURB_AFTER + 1], changed.iloc[:PERTURB_AFTER + 1])
    assert base.iloc[:PERTURB_AFTER + 1].notna().sum() > 0


def test_changes_forecasts_after_t_when_later_rv_is_perturbed():
    # Arrange
    rv = rv_series()
    shocked = rv.copy()
    shocked.iloc[PERTURB_AFTER + 1:] *= SHOCK
    # Act
    base, changed = vol.har_forecast(rv), vol.har_forecast(shocked)
    # Assert
    assert not np.allclose(base.iloc[-1], changed.iloc[-1])


def test_returns_constant_for_har_forecast_of_constant_rv():
    # Arrange
    rv = pd.Series(CONST_RV, index=pd.bdate_range("2018-01-01", periods=N_DAYS))
    # Act
    forecast = vol.har_forecast(rv).dropna()
    # Assert
    assert forecast.to_numpy() == pytest.approx(CONST_RV, rel=1e-6)


def test_gives_no_forecast_until_enough_history_exists_for_har_forecast():
    # Arrange
    rv = rv_series().iloc[:vol.MIN_HISTORY // 2]
    # Act
    forecast = vol.har_forecast(rv)
    # Assert
    assert forecast.isna().all()


@pytest.mark.parametrize("daily_var,expected", [(1e-12, FLOOR), (1.0, CAP), (TARGET_VOL**2 / ANN, TARGET_VOL)])
def test_clips_to_five_and_twenty_five_percent_for_sigma(daily_var, expected):
    # Arrange
    series = pd.Series([daily_var])
    # Act
    sigma = vol.to_sigma(series)
    # Assert
    assert sigma.iloc[0] == pytest.approx(expected)


def test_annualises_daily_std_by_root_252_for_trailing_vol():
    # Arrange
    daily = TARGET_VOL / np.sqrt(ANN)
    signs = np.tile([1.0, -1.0], 100)
    close = pd.Series(100 * np.exp(np.cumsum(signs * daily)), index=pd.bdate_range("2020-01-01", periods=len(signs)))
    # Act
    sigma = vol.trailing_vol(close, window=WINDOW).dropna()
    # Assert
    assert sigma.iloc[-1] == pytest.approx(TARGET_VOL, rel=SIGMA_TOL)


def test_clips_trailing_vol_to_bounds_for_extreme_moves():
    # Arrange
    index = pd.bdate_range("2020-01-01", periods=120)
    calm = pd.Series(100.0 * np.exp(np.cumsum(np.tile([1e-6, -1e-6], 60))), index=index)
    wild = pd.Series(100.0 * np.exp(np.cumsum(np.tile([0.1, -0.1], 60))), index=index)
    # Act
    low, high = vol.trailing_vol(calm).dropna(), vol.trailing_vol(wild).dropna()
    # Assert
    assert low.max() == pytest.approx(FLOOR) and high.min() == pytest.approx(CAP)
