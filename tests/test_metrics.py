import numpy as np
import pandas as pd
import pytest

from hedge_delta import metrics as mt

SEED = 5
N_BOOT = 200
BUSINESS_DAYS_PER_YEAR = 252
UP, DOWN = 0.01, -0.005
THIRD = 1 / 3


def test_returns_largest_peak_to_trough_loss_for_max_drawdown():
    # Arrange
    wealth = pd.Series([100.0, 120.0, 90.0, 110.0, 80.0])
    # Act
    drawdown = mt.max_drawdown(wealth)
    # Assert
    assert drawdown == pytest.approx(80 / 120 - 1)


def test_returns_zero_for_max_drawdown_of_monotone_rising_wealth():
    # Arrange
    wealth = pd.Series([100.0, 101.0, 105.0])
    # Act / Assert
    assert mt.max_drawdown(wealth) == 0.0


def test_averages_worst_five_percent_for_cvar():
    # Arrange
    returns = np.array([0.01] * 38 + [-0.04, -0.02])      # 40 values, worst 5% = 2 values
    # Act
    result = mt.cvar(returns)
    # Assert
    assert result == pytest.approx(-0.03)


def test_uses_single_worst_value_for_cvar_when_sample_is_small():
    # Arrange
    returns = np.array([0.02, -0.07, 0.01])
    # Act / Assert
    assert mt.cvar(returns) == pytest.approx(-0.07)


def test_is_independent_of_order_for_cvar():
    # Arrange
    returns = np.array([0.03, -0.01, -0.05, 0.02, 0.0] * 8)
    # Act / Assert
    assert mt.cvar(returns) == pytest.approx(mt.cvar(returns[::-1]))


def test_returns_month_end_percentage_changes_for_monthly_returns():
    # Arrange
    index = pd.DatetimeIndex(["2021-01-29", "2021-02-26", "2021-03-31"])
    wealth = pd.Series([100.0, 110.0, 99.0], index=index)
    # Act
    monthly = mt.monthly_returns(wealth)
    # Assert
    assert monthly.to_numpy() == pytest.approx([0.10, -0.10])


def paired_returns(n_days=400, seed=SEED):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-01", periods=n_days)
    a = pd.Series(rng.normal(0.0004, 0.006, n_days), index=index)
    b = pd.Series(rng.normal(0.0002, 0.008, n_days), index=index)
    rf = pd.Series(0.0001, index=index)
    return a, b, rf


def test_contains_observed_difference_in_both_confidence_intervals_for_paired_bootstrap():
    # Arrange
    a, b, rf = paired_returns()
    # Act
    out = mt.paired_bootstrap(a, b, rf, n_boot=N_BOOT)
    # Assert
    assert out["d_sharpe_ci"][0] <= out["d_sharpe"] <= out["d_sharpe_ci"][1]
    assert out["d_cvar_ci"][0] <= out["d_cvar"] <= out["d_cvar_ci"][1]


def test_reproduces_results_for_same_seed_in_paired_bootstrap():
    # Arrange
    a, b, rf = paired_returns()
    # Act
    first = mt.paired_bootstrap(a, b, rf, n_boot=N_BOOT, seed=3)
    second = mt.paired_bootstrap(a, b, rf, n_boot=N_BOOT, seed=3)
    # Assert
    assert first == second


def test_gives_zero_difference_for_identical_series_in_paired_bootstrap():
    # Arrange
    a, _, rf = paired_returns()
    # Act
    out = mt.paired_bootstrap(a, a, rf, n_boot=N_BOOT)
    # Assert
    assert out["d_sharpe"] == 0.0 and out["d_cvar"] == 0.0
    assert out["d_sharpe_ci"] == (0.0, 0.0)


def toy_frame():
    n = BUSINESS_DAYS_PER_YEAR
    index = pd.bdate_range("2021-01-04", periods=n + 1)
    growth = np.r_[1.0, np.tile([1 + UP, 1 + DOWN], n // 2)]
    wealth = 100e6 * np.cumprod(growth)
    h = np.r_[np.zeros(n // 2 + 1), np.full(n // 2, 0.5)]
    return pd.DataFrame({"wealth_jpy": wealth, "h": h, "tcost": 0.0, "carry_cost": 0.0,
                         "asset_usd": 1e6, "spot": 150.0}, index=index)


def test_computes_hand_checked_figures_for_summary_on_toy_frame():
    # Arrange
    frame = toy_frame()
    r_jpy = pd.Series(0.0, index=frame.index)
    # Act
    out = mt.summary(frame, r_jpy)
    # Assert
    cycles = BUSINESS_DAYS_PER_YEAR // 2
    assert out["ann_return"] == pytest.approx((1 + UP) ** cycles * (1 + DOWN) ** cycles - 1)
    assert out["max_dd"] == pytest.approx(DOWN)
    assert out["mean_h"] == pytest.approx(0.5 * cycles / (BUSINESS_DAYS_PER_YEAR + 1), rel=1e-9)
    assert out["turnover"] == pytest.approx(0.5)            # one 0 -> 0.5 step over one year
    assert out["tcost_bp"] == 0.0


def test_reports_positive_sharpe_and_vol_for_summary_when_returns_vary():
    # Arrange
    frame = toy_frame()
    # Act
    out = mt.summary(frame, pd.Series(0.0, index=frame.index))
    # Assert
    assert out["ann_vol"] > 0 and out["sharpe"] > 0


def wealth_frame():
    index = pd.bdate_range("2021-01-04", periods=30)
    return pd.DataFrame({"wealth_jpy": 100.0 * 1.01 ** np.arange(30)}, index=index)


def test_measures_from_prior_close_for_episode_return_starting_on_trading_day():
    # Arrange
    frame = wealth_frame()
    # Act
    result = mt.episode_return(frame, "2021-01-12", "2021-01-15")   # Tue..Fri, prior close is Mon
    # Assert
    assert result == pytest.approx(1.01**4 - 1)


def test_measures_from_last_close_before_start_for_episode_return_starting_on_weekend():
    # Arrange
    frame = wealth_frame()
    # Act
    result = mt.episode_return(frame, "2021-01-17", "2021-01-22")   # Sun..Fri, prior close is Fri 15th
    # Assert
    assert result == pytest.approx(1.01**5 - 1)


def test_returns_nan_for_episode_return_with_fewer_than_two_observations():
    # Arrange
    frame = wealth_frame()
    # Act
    result = mt.episode_return(frame, "2021-01-12", "2021-01-12")
    # Assert
    assert np.isnan(result)
