"""Regression tests for defects found in the pre-run code review."""
import numpy as np
import pandas as pd
import pytest

from hedge_delta import metrics as mt
from hedge_delta.engine import Costs, Market, run
from hedge_delta.fxdata import align_weeks

UTC = "UTC"
R_USD, R_JPY = 0.03, 0.0
SPOT = 150.0
ZERO = Costs(0.0, 0.0)
CARRY_TOL = 0.002


def _flat_market(days: int = 120) -> Market:
    idx = pd.bdate_range("2024-01-02", periods=days)
    close = pd.Series(SPOT, index=idx)
    return Market(close, pd.Series(R_USD, index=idx), pd.Series(R_JPY, index=idx), basis=0.0)


def test_pays_forward_carry_on_hedge_opened_after_a_flat_month_end():
    """
    Given a flat book through a month-end roll, then a full hedge opened mid-month
    When spot never moves
    Then the hedge still pays the forward points (the maturity must roll even when flat).
    """
    # Arrange
    market = _flat_market()
    open_day = 45

    def rule(i, state):
        return (1.0, True) if i == open_day else (None, False)

    # Act
    frame = run(market, rule, "late", ZERO).frame
    after = frame.iloc[open_day:]
    hedge_carry = after["hedge_pnl"].sum()
    days = (after.index[-1] - after.index[0]).days

    # Assert: selling USD forward at a discount and rolling it costs about (r_usd - r_jpy) * notional * spot * t
    expected = -R_USD * frame["asset_usd"].iloc[open_day] * SPOT * days / 365
    assert hedge_carry == pytest.approx(expected, rel=0.15)


def test_keeps_shift_zero_for_correct_week_starting_on_us_dst_sunday():
    # Arrange: 2024-03-10 is the US DST start. Bars every minute from Sun 17:00 NY to Fri 17:00 NY.
    start = pd.Timestamp("2024-03-10 17:00").tz_localize("America/New_York")
    end = pd.Timestamp("2024-03-15 17:00").tz_localize("America/New_York")
    opens = pd.date_range(start, end - pd.Timedelta(minutes=1), freq="1min").tz_convert(UTC)
    m1 = pd.Series(SPOT, index=opens)

    # Act
    _, shift = align_weeks(m1)

    # Assert
    assert set(shift.unique()) == {0}


def test_returns_circular_indices_of_requested_shape_from_stationary_bootstrap():
    # Arrange
    n, draws = 50, 7
    rng = np.random.default_rng(1)

    # Act
    ix = mt.stationary_indices(n, draws, 5, rng)

    # Assert
    assert ix.shape == (draws, n)
    assert ix.min() >= 0 and ix.max() < n
