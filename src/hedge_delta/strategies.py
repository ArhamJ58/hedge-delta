"""Hedge-ratio rules. Each factory returns a callable used by engine.run.

A rule sees only information available at the 17:00 NY close of day t (rates are already
lagged; vol forecasts are shifted so day t uses the forecast made at t-1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import gk
from .engine import Market

BAND = 0.05
COST_LOOKBACK = 63
STRIKE_CAP = 0.10
JUMP_DROP = -0.03
JUMP_ADD = 0.25
TENOR_DAYS = 365
CHEAP_COST = 0.02


def quarter_resets(index: pd.DatetimeIndex) -> np.ndarray:
    """First trading day of Jan, Apr, Jul, Oct (and the first day of the sample)."""
    q = index.to_period("Q")
    flags = np.r_[True, q[1:] != q[:-1]]
    return np.asarray(flags)


@dataclass
class SyntheticPutParams:
    kappa: float = 0.02          # strike moneyness per 1% of hedging cost
    vol: str = "har"             # "har" or "trail"
    jump: bool = False
    band: float = BAND


def synthetic_put(market: Market, sigma: pd.Series, params: SyntheticPutParams, log: list | None = None):
    """Hedge ratio = forward delta of a 1Y USD/JPY put reset quarterly, strike set from hedging cost."""
    idx = market.close.index
    S = market.close.to_numpy(float)
    ru, rj = market.r_usd.to_numpy(float), market.r_jpy.to_numpy(float)
    cost63 = market.cost.rolling(COST_LOOKBACK, min_periods=20).mean().shift(1).clip(lower=0).to_numpy()
    sig = sigma.reindex(idx).shift(1).ffill().to_numpy(float)     # forecast made at t-1
    ret5 = np.log(market.close).diff(5).to_numpy()
    resets = quarter_resets(idx)
    st = {"K": None, "expiry": None}

    def rule(i: int, state: dict):
        if resets[i] or st["K"] is None:
            cost = cost63[i] if np.isfinite(cost63[i]) else 0.0
            m = min(STRIKE_CAP, params.kappa * cost * 100)
            st["K"] = S[i] * (1 - m)
            st["expiry"] = idx[i] + pd.Timedelta(days=TENOR_DAYS)
        tau = max((st["expiry"] - idx[i]).days, 1) / 365.0
        s = sig[i] if np.isfinite(sig[i]) else 0.10
        h = float(-gk.put_forward_delta(S[i], st["K"], tau, s, rj[i], ru[i] + market.basis))
        if params.jump and np.isfinite(ret5[i]) and ret5[i] <= JUMP_DROP:
            h = min(1.0, h + JUMP_ADD)
        if log is not None:
            log.append((idx[i], h, st["K"], tau, s))
        held = state["h_held"]
        return h, i == 0 or abs(h - held) > params.band
    return rule


def constant(h: float):
    def rule(i: int, state: dict):
        return h, i == 0 or state["roll"]
    return rule


def cheap_hedge(market: Market):
    cost63 = market.cost.rolling(COST_LOOKBACK, min_periods=20).mean().shift(1).to_numpy()

    def rule(i: int, state: dict):
        if i == 0 or state["roll"]:
            c = cost63[i]
            return (1.0 if (np.isfinite(c) and c < CHEAP_COST) else 0.0), True
        return None, False
    return rule


def trend(market: Market, window: int = 200):
    close = market.close
    signal = (close.shift(1) < close.rolling(window, min_periods=window).mean().shift(1)).to_numpy()

    def rule(i: int, state: dict):
        h = 1.0 if signal[i] else 0.0
        return h, i == 0 or h != state["h_held"] or state["roll"]
    return rule
