"""Garman–Kohlhagen FX options. S, K in JPY per USD; r_d = JPY rate, r_f = USD rate (continuous, decimal).

Vectorised: every argument can be a float or a numpy array.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

DAYS_PER_YEAR = 365.0


def d1_d2(S, K, tau, sigma, r_d, r_f):
    S, K, tau, sigma = (np.asarray(x, dtype=float) for x in (S, K, tau, sigma))
    vol_t = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r_d - r_f + 0.5 * sigma**2) * tau) / vol_t
    return d1, d1 - vol_t


def call(S, K, tau, sigma, r_d, r_f):
    d1, d2 = d1_d2(S, K, tau, sigma, r_d, r_f)
    return S * np.exp(-r_f * tau) * norm.cdf(d1) - K * np.exp(-r_d * tau) * norm.cdf(d2)


def put(S, K, tau, sigma, r_d, r_f):
    d1, d2 = d1_d2(S, K, tau, sigma, r_d, r_f)
    return K * np.exp(-r_d * tau) * norm.cdf(-d2) - S * np.exp(-r_f * tau) * norm.cdf(-d1)


def put_spot_delta(S, K, tau, sigma, r_d, r_f):
    d1, _ = d1_d2(S, K, tau, sigma, r_d, r_f)
    return -np.exp(-r_f * tau) * norm.cdf(-d1)


def put_forward_delta(S, K, tau, sigma, r_d, r_f):
    """Delta with respect to the forward. Used as the hedge ratio because the hedge is done in forwards."""
    d1, _ = d1_d2(S, K, tau, sigma, r_d, r_f)
    return -norm.cdf(-d1)


def put_premium_adjusted_delta(S, K, tau, sigma, r_d, r_f):
    """Spot delta net of the USD premium (the USD/JPY market quoting convention)."""
    _, d2 = d1_d2(S, K, tau, sigma, r_d, r_f)
    return -np.exp(-r_d * tau) * (K / S) * norm.cdf(-d2)


def gamma(S, K, tau, sigma, r_d, r_f):
    d1, _ = d1_d2(S, K, tau, sigma, r_d, r_f)
    return np.exp(-r_f * tau) * norm.pdf(d1) / (S * sigma * np.sqrt(tau))


def vega(S, K, tau, sigma, r_d, r_f):
    """Per 1.00 change in sigma (divide by 100 for per vol point)."""
    d1, _ = d1_d2(S, K, tau, sigma, r_d, r_f)
    return S * np.exp(-r_f * tau) * norm.pdf(d1) * np.sqrt(tau)


def put_theta(S, K, tau, sigma, r_d, r_f):
    """d(price)/d(calendar time), per year (negative = decay). Divide by 365 for per day."""
    d1, d2 = d1_d2(S, K, tau, sigma, r_d, r_f)
    return (-S * np.exp(-r_f * tau) * norm.pdf(d1) * sigma / (2 * np.sqrt(tau))
            + r_d * K * np.exp(-r_d * tau) * norm.cdf(-d2)
            - r_f * S * np.exp(-r_f * tau) * norm.cdf(-d1))
