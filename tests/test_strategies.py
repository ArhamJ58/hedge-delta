import numpy as np
import pandas as pd
import pytest

from hedge_delta import strategies as st
from hedge_delta.engine import Costs, Market, month_end_flags, run

SIGMA = 0.10
BAND = 0.05
INSIDE_BAND, OUTSIDE_BAND = 0.04, 0.06
SPOT0 = 150.0
SPOT_MOVES = np.linspace(0.80, 1.20, 21)
STRIKE_CAP = 0.10
KAPPA = 0.02
COST = 0.03 - 0.005 + 0.003
MA_WINDOW = 200
CHEAP_THRESHOLD = 0.02
JUMP_ADD = 0.25


def sigma_series(index):
    return pd.Series(SIGMA, index=index)


def two_day_market(second_spot, r_usd=0.03, r_jpy=0.005, basis=0.0):
    index = pd.DatetimeIndex(["2021-02-01", "2021-02-02"])
    return Market(pd.Series([SPOT0, second_spot], index=index), pd.Series(r_usd, index=index),
                  pd.Series(r_jpy, index=index), basis=basis)


def second_day_hedge(second_spot):
    log = []
    market = two_day_market(second_spot)
    rule = st.synthetic_put(market, sigma_series(market.close.index), st.SyntheticPutParams(), log=log)
    state = {"h_held": 0.0, "roll": False}
    rule(0, state)
    rule(1, state)
    return log[1][1]


def drive(rule, n, roll=None):
    """Call a rule over n days and return the list of (target, trade)."""
    roll = roll if roll is not None else np.zeros(n, bool)
    return [rule(i, {"h_held": 0.0, "roll": bool(roll[i])}) for i in range(n)]


def test_rises_when_spot_falls_for_synthetic_put_hedge_ratio():
    # Arrange / Act
    hedges = [second_day_hedge(SPOT0 * m) for m in SPOT_MOVES]
    # Assert
    assert all(at_lower_spot > at_higher_spot for at_lower_spot, at_higher_spot in zip(hedges[:-1], hedges[1:]))


def test_stays_within_zero_and_one_for_synthetic_put_hedge_ratio_under_extreme_moves():
    # Arrange / Act
    hedges = [second_day_hedge(SPOT0 * m) for m in (0.2, 0.5, 1.0, 2.0, 5.0)]
    # Assert
    assert all(0.0 <= h <= 1.0 for h in hedges)


@pytest.mark.parametrize("held_gap,expect_trade", [(INSIDE_BAND, False), (OUTSIDE_BAND, True)])
def test_trades_only_when_hedge_change_exceeds_band(held_gap, expect_trade):
    # Arrange
    log = []
    market = two_day_market(SPOT0)
    rule = st.synthetic_put(market, sigma_series(market.close.index), st.SyntheticPutParams(), log=log)
    rule(0, {"h_held": 0.0, "roll": False})
    target = log[0][1]
    # Act
    _, trade = rule(1, {"h_held": target - held_gap, "roll": False})
    # Assert
    assert trade is expect_trade


def reset_market(n_days=100):
    index = pd.bdate_range("2021-01-04", periods=n_days)
    rng = np.random.default_rng(1)
    close = pd.Series(SPOT0 * np.exp(np.cumsum(rng.normal(0, 0.005, n_days))), index=index)
    return close


@pytest.mark.parametrize("kappa,expected_move", [(KAPPA, KAPPA * COST * 100), (5.0, STRIKE_CAP)])
def test_sets_strike_from_cost_with_cap_on_quarterly_reset(kappa, expected_move):
    # Arrange
    close = reset_market()
    market = Market(close, pd.Series(0.03, index=close.index), pd.Series(0.005, index=close.index), basis=0.003)
    log = []
    rule = st.synthetic_put(market, sigma_series(close.index), st.SyntheticPutParams(kappa=kappa), log=log)
    # Act
    drive(rule, len(close))
    # Assert
    reset_pos = close.index.get_loc(pd.Timestamp("2021-04-01"))
    strikes = {i: log[i][2] for i in range(len(log))}
    assert strikes[reset_pos] == pytest.approx(close.iloc[reset_pos] * (1 - expected_move))
    assert strikes[reset_pos + 5] == pytest.approx(strikes[reset_pos])       # fixed within the quarter


def test_sets_strike_at_spot_when_hedging_cost_is_negative():
    # Arrange
    close = reset_market()
    market = Market(close, pd.Series(0.0, index=close.index), pd.Series(0.03, index=close.index), basis=0.0)
    log = []
    rule = st.synthetic_put(market, sigma_series(close.index), st.SyntheticPutParams(kappa=KAPPA), log=log)
    # Act
    drive(rule, len(close))
    # Assert
    reset_pos = close.index.get_loc(pd.Timestamp("2021-04-01"))
    assert log[reset_pos][2] == pytest.approx(close.iloc[reset_pos])


def test_adds_jump_overlay_capped_at_one_after_five_day_drop():
    # Arrange
    n = 12
    index = pd.bdate_range("2021-02-01", periods=n)
    close = pd.Series(SPOT0, index=index)
    close.iloc[-1] = SPOT0 * 0.96
    market = Market(close, pd.Series(0.03, index=index), pd.Series(0.005, index=index))
    plain, jump = [], []
    drive(st.synthetic_put(market, sigma_series(index), st.SyntheticPutParams(jump=False), log=plain), n)
    drive(st.synthetic_put(market, sigma_series(index), st.SyntheticPutParams(jump=True), log=jump), n)
    # Act
    base_h, jump_h = plain[-1][1], jump[-1][1]
    # Assert
    assert jump_h == pytest.approx(min(1.0, base_h + JUMP_ADD))


def test_flags_first_trading_day_of_each_quarter_in_quarter_resets():
    # Arrange
    index = pd.DatetimeIndex(["2020-12-30", "2020-12-31", "2021-01-04", "2021-03-31", "2021-04-01",
                              "2021-06-30", "2021-07-01", "2021-10-01"])
    # Act
    flags = st.quarter_resets(index)
    # Assert
    assert flags.tolist() == [True, False, True, False, True, False, True, True]


def trend_market(close):
    idx = close.index
    return Market(close, pd.Series(0.03, index=idx), pd.Series(0.005, index=idx))


def trend_closes(today_close, n=260):
    close = pd.Series(100.0, index=pd.bdate_range("2021-01-04", periods=n))
    close.iloc[-1] = today_close
    return close


@pytest.mark.parametrize("today_close", [50.0, 200.0])
def test_ignores_todays_close_for_trend_hedge_ratio(today_close):
    # Arrange
    baseline = st.trend(trend_market(trend_closes(100.0)))
    perturbed = st.trend(trend_market(trend_closes(today_close)))
    last = 259
    state = {"h_held": 0.0, "roll": False}
    # Act / Assert
    assert perturbed(last, state)[0] == baseline(last, state)[0]


@pytest.mark.parametrize("yesterday_close,expected_h", [(50.0, 1.0), (200.0, 0.0)])
def test_follows_yesterdays_close_versus_moving_average_for_trend_hedge_ratio(yesterday_close, expected_h):
    # Arrange
    close = trend_closes(100.0)
    close.iloc[-2] = yesterday_close
    rule = st.trend(trend_market(close))
    # Act
    h, _ = rule(len(close) - 1, {"h_held": 0.5, "roll": False})
    # Assert
    assert h == expected_h


def test_trades_only_at_month_end_for_cheap_hedge(make_market):
    # Arrange
    market = make_market(n_days=150, r_usd=0.03, r_jpy=0.005)
    roll = month_end_flags(market.close.index)
    # Act
    out = drive(st.cheap_hedge(market), len(roll), roll)
    # Assert
    for i, (h, trade) in enumerate(out):
        if i > 0 and not roll[i]:
            assert (h, trade) == (None, False)
        elif i > 0:
            assert trade is True


@pytest.mark.parametrize("r_usd,expected_h", [(0.01, 1.0), (0.05, 0.0)])
def test_hedges_fully_only_when_trailing_cost_is_below_threshold_for_cheap_hedge(make_market, r_usd, expected_h):
    # Arrange
    market = make_market(n_days=120, r_usd=r_usd, r_jpy=0.005)
    roll = month_end_flags(market.close.index)
    first_roll_after_lookback = int(np.flatnonzero(roll & (np.arange(len(roll)) > 30))[0])
    # Act
    h, _ = st.cheap_hedge(market)(first_roll_after_lookback, {"h_held": 0.0, "roll": True})
    # Assert
    assert h == expected_h


def test_runs_through_engine_without_error_for_synthetic_put(make_market):
    # Arrange
    market = make_market(n_days=300, basis=0.003)
    rule = st.synthetic_put(market, sigma_series(market.close.index), st.SyntheticPutParams())
    # Act
    frame = run(market, rule, "SP", Costs()).frame
    # Assert
    assert frame["h"].between(0.0, 1.0).all()
