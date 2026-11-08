"""Shared synthetic-data builders. Plain helpers, no hidden global state."""
import numpy as np
import pandas as pd
import pytest

from hedge_delta.engine import Market

SEED = 20240607
START_SPOT = 150.0


@pytest.fixture
def make_market():
    def _make(n_days=520, start="2021-01-04", r_usd=0.03, r_jpy=0.005, basis=0.0,
              spot_vol=0.10, flat=False, seed=SEED):
        index = pd.bdate_range(start, periods=n_days)
        if flat:
            close = np.full(n_days, START_SPOT)
        else:
            rng = np.random.default_rng(seed)
            close = START_SPOT * np.exp(np.cumsum(rng.normal(0.0, spot_vol / np.sqrt(252), n_days)))
        return Market(pd.Series(close, index=index),
                      pd.Series(r_usd, index=index), pd.Series(r_jpy, index=index), basis=basis)
    return _make
