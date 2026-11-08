"""Addendum items (prereg-v1.1/1.2): Greeks breakdown, 10y Treasury asset, SP-WW, monthly re-sizing."""
import copy
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hedge_delta import extras, gk
from hedge_delta import strategies as st
from hedge_delta.engine import Costs, run
from hedge_delta.study import DESIGN

RUN = Path(__file__).resolve().parents[1] / "outputs" / "run.pkl"
needs_run = pytest.mark.skipif(not RUN.exists(), reason="needs outputs/run.pkl from the real run")


@pytest.fixture(scope="module")
def locked():
    with open(RUN, "rb") as fh:
        return pickle.load(fh)


def test_black_put_matches_gk_put_grossed_up():
    S, K, tau, sig, rd, rf = 150.0, 145.0, 0.8, 0.11, 0.004, 0.045
    F = S * np.exp((rd - rf) * tau)
    v, _ = extras.black_put(F, K, tau, sig)
    assert v == pytest.approx(gk.put(S, K, tau, sig, rd, rf) * np.exp(rd * tau), rel=1e-12)


def test_par_bond_duration_at_four_percent():
    dur, conv = extras.par_duration_convexity(np.array([0.04]))
    assert dur[0] == pytest.approx(8.1757, abs=1e-3)   # (1 - 1.02**-20) / 0.04
    assert 70 < conv[0] < 90


def test_ust_returns_flat_yield_earns_the_yield():
    idx = pd.bdate_range("2020-01-01", periods=300)
    r = extras.ust10_returns(pd.Series(4.0, index=idx), idx)
    years = (idx[-1] - idx[0]).days / 365
    assert np.log((1 + r).prod()) / years == pytest.approx(0.04, abs=2e-4)


def test_resize_monthly_puts_cash_into_the_asset_at_each_roll(make_market):
    market = make_market(n_days=400)
    frame = run(market, st.constant(0.5), "H50", Costs(trade_pips=0, roll_pips=0), resize_monthly=True).frame
    rolls = frame.index.to_period("M") != frame.index.to_period("M").to_series().shift(-1).to_numpy()
    assert np.abs(frame["cash_jpy"].to_numpy()[rolls][:-1]).max() < 1e-6
    lev = frame["asset_usd"] * frame["spot"] / frame["wealth_jpy"]
    assert lev[rolls].sub(1).abs().max() < 1e-9


@needs_run
def test_attribution_identity_and_small_residual(locked):
    d = extras.attribution(locked)
    rebuilt = d.dV - d.gamma - d.theta - d.vega - d.resid + d.band + d.mismatch
    assert np.abs(d.hedge - rebuilt).max() < 1e-10
    assert d.resid.abs().sum() / d.dV.abs().sum() < 0.02


@needs_run
def test_attribution_hedge_matches_engine_pnl(locked):
    d = extras.attribution(locked)
    f = locked["frames"]["SP"]
    assert (d.hedge * f["asset_usd"].shift(1).reindex(d.index)).sum() == pytest.approx(f["hedge_pnl"].sum(), rel=1e-9)


@needs_run
def test_ww_constant_gives_mean_band_of_five_percent_in_design(locked):
    c = extras.ww_constant(locked)
    mk = locked["market"]
    bands: list = []
    rule = extras.synthetic_put_ww(mk, locked["vols"]["har"], st.SyntheticPutParams(kappa=locked["kappa"]), c,
                                   bands=bands)
    run(mk, rule, "SP-WW")
    b = pd.Series(bands, index=mk.close.index).loc[DESIGN[0]:DESIGN[1]]
    assert b.mean() == pytest.approx(0.05, abs=0.002)    # clipping moves it slightly


@needs_run
def test_bond_asset_leaves_sp_hedge_path_unchanged(locked):
    mk = copy.copy(locked["market"])
    idx = mk.close.index
    mk.asset_return = extras.ust10_returns(pd.Series(4.0, index=idx), idx)
    f = run(mk, st.synthetic_put(mk, locked["vols"]["har"], st.SyntheticPutParams(kappa=locked["kappa"])), "SP").frame
    assert np.array_equal(f["h"].to_numpy(), locked["frames"]["SP"]["h"].to_numpy())
