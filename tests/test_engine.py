import numpy as np
import pandas as pd
import pytest

from hedge_delta import strategies as st
from hedge_delta.engine import PIP, Costs, Market, month_end_flags, run

NOTIONAL = 100e6
NO_COSTS = Costs(trade_pips=0.0, roll_pips=0.0)
R_USD, R_JPY = 0.03, 0.005
BP = 1e-4
TOLERANCE_BP_PER_YEAR = 2.0
DAYS_PER_YEAR = 365.0
TRADE_PIPS, ROLL_PIPS = 0.5, 0.25
FLAT_SPOT = 150.0


def annualised_log_return(frame):
    years = (frame.index[-1] - frame.index[0]).days / DAYS_PER_YEAR
    return np.log(frame["wealth_jpy"].iloc[-1] / frame["wealth_jpy"].iloc[0]) / years


def test_earns_jpy_rate_for_full_hedge_without_costs_or_basis(make_market):
    # Arrange
    market = make_market(n_days=1300, r_usd=R_USD, r_jpy=R_JPY, basis=0.0)
    # Act
    frame = run(market, st.constant(1.0), "H100", NO_COSTS, NOTIONAL).frame
    # Assert
    assert annualised_log_return(frame) == pytest.approx(R_JPY, abs=TOLERANCE_BP_PER_YEAR * BP)


def test_equals_asset_times_spot_for_wealth_when_unhedged(make_market):
    # Arrange
    market = make_market(n_days=300)
    # Act
    frame = run(market, st.constant(0.0), "H0", Costs(), NOTIONAL).frame
    # Assert
    assert frame["wealth_jpy"].to_numpy() == pytest.approx((frame["asset_usd"] * frame["spot"]).to_numpy(), rel=1e-12)
    assert frame["hedge_usd"].abs().max() == 0.0


def test_accrues_asset_at_lagged_usd_rate_when_unhedged(make_market):
    # Arrange
    market = make_market(n_days=120, r_usd=R_USD)
    # Act
    frame = run(market, st.constant(0.0), "H0", Costs(), NOTIONAL).frame
    # Assert
    days = (frame.index[-1] - frame.index[0]).days
    assert frame["asset_usd"].iloc[-1] == pytest.approx(NOTIONAL * np.exp(R_USD * days / DAYS_PER_YEAR), rel=1e-12)


def test_charges_trade_pips_times_notional_change_on_each_trade(make_market):
    # Arrange
    first_h, later_h, trade_day = 0.5, 0.8, 5
    market = make_market(n_days=30)

    def strategy(i, state):
        if i == 0:
            return first_h, True
        return (later_h, True) if i == trade_day else (None, False)
    costs = Costs(trade_pips=TRADE_PIPS, roll_pips=0.0)
    # Act
    frame = run(market, strategy, "custom", costs, NOTIONAL).frame
    # Assert
    first_trade = abs(frame["hedge_usd"].iloc[0] - 0.0)
    second_trade = abs(frame["hedge_usd"].iloc[trade_day] - frame["hedge_usd"].iloc[trade_day - 1])
    assert frame["tcost"].iloc[0] == pytest.approx(TRADE_PIPS * PIP * first_trade)
    assert frame["tcost"].iloc[trade_day] == pytest.approx(TRADE_PIPS * PIP * second_trade)
    assert frame["tcost"].drop(frame.index[[0, trade_day]]).abs().sum() == 0.0


def test_scales_costs_linearly_when_cost_multiplier_doubles(make_market):
    # Arrange
    market = make_market(n_days=200)
    # Act
    base = run(market, st.constant(1.0), "H100", Costs(scale=1.0), NOTIONAL).frame["tcost"].sum()
    doubled = run(market, st.constant(1.0), "H100", Costs(scale=2.0), NOTIONAL).frame["tcost"].sum()
    # Assert
    assert doubled == pytest.approx(2 * base)


def test_charges_roll_pips_on_outstanding_notional_at_month_end(make_market):
    # Arrange
    market = make_market(n_days=80)
    costs = Costs(trade_pips=0.0, roll_pips=ROLL_PIPS)
    # Act
    frame = run(market, st.constant(1.0), "H100", costs, NOTIONAL).frame
    # Assert
    roll_rows = np.flatnonzero(month_end_flags(frame.index) & (np.arange(len(frame)) > 0))
    for i in roll_rows:
        assert frame["tcost"].iloc[i] == pytest.approx(ROLL_PIPS * PIP * frame["hedge_usd"].iloc[i - 1])


def test_flags_last_trading_day_of_each_month_in_month_end_flags():
    # Arrange
    index = pd.DatetimeIndex(["2021-01-28", "2021-01-29", "2021-02-01", "2021-02-26", "2021-03-01", "2021-03-02"])
    # Act
    flags = month_end_flags(index)
    # Assert
    assert flags.tolist() == [False, True, False, True, False, True]


def test_keeps_accruing_forward_carry_in_month_after_roll_with_positive_rate_gap():
    # Arrange: flat spot, forward points make F < S, so each month the hedge bleeds the carry.
    index = pd.bdate_range("2021-01-12", "2021-04-30")
    r_usd, r_jpy = 0.05, 0.0
    market = Market(pd.Series(FLAT_SPOT, index=index), pd.Series(r_usd, index=index),
                    pd.Series(r_jpy, index=index), basis=0.0)
    # Act
    frame = run(market, st.constant(1.0), "H100", NO_COSTS, NOTIONAL).frame
    # Assert
    feb = frame.loc["2021-02-01":"2021-02-26"]
    roll_day, maturity, last_day = pd.Timestamp("2021-01-29"), pd.Timestamp("2021-02-28"), pd.Timestamp("2021-02-26")
    tau_roll, tau_last = (maturity - roll_day).days / DAYS_PER_YEAR, (maturity - last_day).days / DAYS_PER_YEAR
    notional_jpy = frame.loc[roll_day, "hedge_usd"] * FLAT_SPOT
    expected = notional_jpy * (np.exp((r_jpy - r_usd) * tau_roll) - np.exp((r_jpy - r_usd) * tau_last))
    assert feb["hedge_pnl"].sum() == pytest.approx(expected, rel=1e-9)


def test_produces_finite_wealth_across_month_ends_when_hedged(make_market):
    # Arrange
    market = make_market(n_days=400, basis=0.003)
    # Act
    frame = run(market, st.constant(1.0), "H100", Costs(), NOTIONAL).frame
    # Assert
    assert np.isfinite(frame.to_numpy(float)).all()
