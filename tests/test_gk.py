import numpy as np
import pytest

from hedge_delta import gk

CASES = [  # S, K, tau, sigma, r_d (JPY), r_f (USD)
    (150.0, 150.0, 1.00, 0.10, 0.005, 0.030),
    (140.0, 150.0, 0.75, 0.12, 0.010, 0.040),
    (160.0, 145.0, 0.50, 0.08, 0.000, 0.050),
    (150.0, 135.0, 0.25, 0.15, 0.020, 0.020),
]
BUMP = 1e-4          # relative bump for central differences
REL_TOL = 1e-5
DAYS_PER_YEAR = 365.0
DEEP_MONEY = 1e3     # S/K multiplier for deep ITM/OTM
LIMIT_TOL = 1e-8
RD, RF, SIGMA, TAU, K = 0.01, 0.04, 0.10, 0.5, 150.0

case_ids = [f"S{c[0]:.0f}-K{c[1]:.0f}-tau{c[2]}" for c in CASES]


def central(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


@pytest.mark.parametrize("S,K,tau,sigma,rd,rf", CASES, ids=case_ids)
def test_matches_finite_difference_for_put_spot_delta(S, K, tau, sigma, rd, rf):
    # Arrange
    h = S * BUMP
    # Act
    numeric = central(lambda s: gk.put(s, K, tau, sigma, rd, rf), S, h)
    # Assert
    assert gk.put_spot_delta(S, K, tau, sigma, rd, rf) == pytest.approx(numeric, rel=REL_TOL)


@pytest.mark.parametrize("S,K,tau,sigma,rd,rf", CASES, ids=case_ids)
def test_matches_finite_difference_for_gamma(S, K, tau, sigma, rd, rf):
    # Arrange
    h = S * BUMP
    # Act
    numeric = central(lambda s: gk.put_spot_delta(s, K, tau, sigma, rd, rf), S, h)
    # Assert
    assert gk.gamma(S, K, tau, sigma, rd, rf) == pytest.approx(numeric, rel=REL_TOL)


@pytest.mark.parametrize("S,K,tau,sigma,rd,rf", CASES, ids=case_ids)
def test_matches_finite_difference_for_vega_of_put_and_call(S, K, tau, sigma, rd, rf):
    # Arrange
    h = sigma * BUMP
    # Act
    put_num = central(lambda v: gk.put(S, K, tau, v, rd, rf), sigma, h)
    call_num = central(lambda v: gk.call(S, K, tau, v, rd, rf), sigma, h)
    # Assert
    vega = gk.vega(S, K, tau, sigma, rd, rf)
    assert vega == pytest.approx(put_num, rel=REL_TOL)
    assert vega == pytest.approx(call_num, rel=REL_TOL)


@pytest.mark.parametrize("S,K,tau,sigma,rd,rf", CASES, ids=case_ids)
def test_matches_negative_tenor_derivative_for_put_theta(S, K, tau, sigma, rd, rf):
    # Arrange
    h = tau * BUMP
    # Act
    numeric = -central(lambda t: gk.put(S, K, t, sigma, rd, rf), tau, h)
    # Assert
    assert gk.put_theta(S, K, tau, sigma, rd, rf) == pytest.approx(numeric, rel=REL_TOL)


@pytest.mark.parametrize("S,K,tau,sigma,rd,rf", CASES, ids=case_ids)
def test_holds_put_call_parity_for_garman_kohlhagen_prices(S, K, tau, sigma, rd, rf):
    # Arrange
    expected = S * np.exp(-rf * tau) - K * np.exp(-rd * tau)
    # Act
    difference = gk.call(S, K, tau, sigma, rd, rf) - gk.put(S, K, tau, sigma, rd, rf)
    # Assert
    assert difference == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("S,K,tau,sigma,rd,rf", CASES, ids=case_ids)
def test_equals_spot_delta_times_foreign_growth_for_forward_delta(S, K, tau, sigma, rd, rf):
    # Arrange
    spot_delta = gk.put_spot_delta(S, K, tau, sigma, rd, rf)
    # Act
    forward_delta = gk.put_forward_delta(S, K, tau, sigma, rd, rf)
    # Assert
    assert forward_delta == pytest.approx(spot_delta * np.exp(rf * tau), rel=1e-12)


@pytest.mark.parametrize("S,K,tau,sigma,rd,rf", CASES[:3], ids=case_ids[:3])
def test_equals_spot_delta_minus_premium_over_spot_for_premium_adjusted_delta(S, K, tau, sigma, rd, rf):
    # Arrange
    expected = gk.put_spot_delta(S, K, tau, sigma, rd, rf) - gk.put(S, K, tau, sigma, rd, rf) / S
    # Act
    actual = gk.put_premium_adjusted_delta(S, K, tau, sigma, rd, rf)
    # Assert
    assert actual == pytest.approx(expected, rel=1e-12)


def test_matches_premium_adjusted_formula_when_rates_are_equal():
    # Arrange
    S, rate = 150.0, 0.02
    expected = gk.put_spot_delta(S, K, TAU, SIGMA, rate, rate) - gk.put(S, K, TAU, SIGMA, rate, rate) / S
    # Act
    actual = gk.put_premium_adjusted_delta(S, K, TAU, SIGMA, rate, rate)
    # Assert
    assert actual == pytest.approx(expected, rel=1e-12)


def test_tends_to_zero_for_put_greeks_when_deep_out_of_the_money():
    # Arrange
    S = K * DEEP_MONEY
    # Act
    values = [gk.put(S, K, TAU, SIGMA, RD, RF), gk.put_spot_delta(S, K, TAU, SIGMA, RD, RF),
              gk.put_forward_delta(S, K, TAU, SIGMA, RD, RF), gk.gamma(S, K, TAU, SIGMA, RD, RF),
              gk.vega(S, K, TAU, SIGMA, RD, RF)]
    # Assert
    assert values == pytest.approx([0.0] * len(values), abs=LIMIT_TOL)


def test_approaches_discounted_intrinsic_value_for_put_when_deep_in_the_money():
    # Arrange
    S = K / DEEP_MONEY
    # Act
    price = gk.put(S, K, TAU, SIGMA, RD, RF)
    spot_delta = gk.put_spot_delta(S, K, TAU, SIGMA, RD, RF)
    forward_delta = gk.put_forward_delta(S, K, TAU, SIGMA, RD, RF)
    # Assert
    assert price == pytest.approx(K * np.exp(-RD * TAU) - S * np.exp(-RF * TAU), rel=1e-9)
    assert spot_delta == pytest.approx(-np.exp(-RF * TAU), rel=1e-9)
    assert forward_delta == pytest.approx(-1.0, rel=1e-9)


def test_accepts_arrays_and_returns_elementwise_results_for_vectorised_delta():
    # Arrange
    spots = np.array([140.0, 150.0, 160.0])
    # Act
    deltas = gk.put_forward_delta(spots, K, TAU, SIGMA, RD, RF)
    # Assert
    expected = [float(gk.put_forward_delta(s, K, TAU, SIGMA, RD, RF)) for s in spots]
    assert deltas == pytest.approx(expected)
