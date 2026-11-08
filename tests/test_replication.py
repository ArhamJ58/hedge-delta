"""Delta-hedging a short USD/JPY put with the GK spot delta replicates the payoff as steps grow."""
import numpy as np
import pytest

from hedge_delta import gk

SEED = 12345
N_PATHS = 4000
S0, K, TENOR, SIGMA = 150.0, 150.0, 0.25, 0.10
R_D, R_F = 0.005, 0.03                      # JPY, USD
DRIFT = R_D - R_F                           # risk-neutral drift: hedging error has zero mean
STEP_COUNTS = (26, 52, 104)
FINE_STEPS = STEP_COUNTS[-1]
Z_BOUND = 3.0
RATIO_LOW, RATIO_HIGH = 0.55, 0.85


@pytest.fixture(scope="module")
def log_increments():
    rng = np.random.default_rng(SEED)
    dt = TENOR / FINE_STEPS
    return (DRIFT - 0.5 * SIGMA**2) * dt + SIGMA * np.sqrt(dt) * rng.standard_normal((N_PATHS, FINE_STEPS))


def hedging_errors(log_increments, n_steps):
    """Terminal JPY value of the hedge portfolio minus the put payoff owed."""
    block = FINE_STEPS // n_steps
    coarse = log_increments.reshape(N_PATHS, n_steps, block).sum(axis=2)
    spot = S0 * np.exp(np.concatenate([np.zeros((N_PATHS, 1)), np.cumsum(coarse, axis=1)], axis=1))
    dt = TENOR / n_steps
    units = gk.put_spot_delta(spot[:, 0], K, TENOR, SIGMA, R_D, R_F)        # short USD to hedge a short put
    cash = float(gk.put(S0, K, TENOR, SIGMA, R_D, R_F)) - units * spot[:, 0]
    for k in range(1, n_steps + 1):
        cash = cash * np.exp(R_D * dt)
        units = units * np.exp(R_F * dt)
        if k < n_steps:
            new_units = gk.put_spot_delta(spot[:, k], K, TENOR - k * dt, SIGMA, R_D, R_F)
            cash = cash - (new_units - units) * spot[:, k]
            units = new_units
    return cash + units * spot[:, -1] - np.maximum(K - spot[:, -1], 0.0)


@pytest.mark.parametrize("n_steps", STEP_COUNTS)
def test_has_mean_within_three_standard_errors_of_zero_for_hedging_error(log_increments, n_steps):
    # Arrange / Act
    err = hedging_errors(log_increments, n_steps)
    # Assert
    standard_error = err.std(ddof=1) / np.sqrt(N_PATHS)
    assert abs(err.mean()) < Z_BOUND * standard_error


def test_shrinks_error_std_by_root_two_when_hedging_steps_double(log_increments):
    # Arrange / Act
    std = {n: hedging_errors(log_increments, n).std(ddof=1) for n in STEP_COUNTS}
    # Assert
    for coarse, fine in zip(STEP_COUNTS[:-1], STEP_COUNTS[1:]):
        assert RATIO_LOW <= std[fine] / std[coarse] <= RATIO_HIGH
