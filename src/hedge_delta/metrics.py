"""Performance metrics in JPY and the paired block bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252
MONTH = 21


def daily_returns(wealth: pd.Series) -> pd.Series:
    return wealth.pct_change().dropna()


def max_drawdown(wealth: pd.Series) -> float:
    return float((wealth / wealth.cummax() - 1).min())


def cvar(returns: np.ndarray, q: float = 0.05) -> float:
    """Average of the worst q share of returns (a negative number = loss)."""
    r = np.sort(np.asarray(returns, float))
    k = max(int(np.floor(q * len(r))), 1)
    return float(r[:k].mean())


def monthly_returns(wealth: pd.Series) -> pd.Series:
    m = wealth.resample("ME").last()
    return m.pct_change().dropna()


def summary(frame: pd.DataFrame, r_jpy: pd.Series, start=None, end=None) -> dict:
    f = frame.loc[start:end]
    w = f["wealth_jpy"]
    r = daily_returns(w)
    rf = r_jpy.reindex(r.index).ffill().fillna(0) / ANN
    years = len(r) / ANN
    total = float(w.iloc[-1] / w.iloc[0])
    excess = r - rf
    h = f["h"]
    return {
        "ann_return": total ** (1 / years) - 1 if years > 0 else np.nan,
        "ann_vol": float(r.std() * np.sqrt(ANN)),
        "sharpe": float(excess.mean() / r.std() * np.sqrt(ANN)) if r.std() > 0 else np.nan,
        "max_dd": max_drawdown(w),
        "cvar5_month": cvar(monthly_returns(w).to_numpy()),
        "mean_h": float(h.mean()),
        "turnover": float(h.diff().abs().sum() / years) if years > 0 else np.nan,
        "tcost_bp": float(f["tcost"].sum() / (f["asset_usd"] * f["spot"]).mean() / years * 1e4),
        "carry_cost_bp": float(f["carry_cost"].sum() / (f["asset_usd"] * f["spot"]).mean() / years * 1e4),
    }


def episode_return(frame: pd.DataFrame, start: str, end: str) -> float:
    w = frame["wealth_jpy"].loc[start:end]
    if len(w) < 2:
        return np.nan
    before = frame["wealth_jpy"].loc[:pd.Timestamp(start) - pd.Timedelta(days=1)]
    base = before.iloc[-1] if len(before) else w.iloc[0]   # last close before the episode starts
    return float(w.iloc[-1] / base - 1)


def _stationary_indices(n: int, mean_block: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    p = 1.0 / mean_block
    for t in range(1, n):
        idx[t] = rng.integers(n) if rng.random() < p else (idx[t - 1] + 1) % n
    return idx


def _sharpe(r: np.ndarray, rf: np.ndarray) -> float:
    s = r.std()
    return float((r - rf).mean() / s * np.sqrt(ANN)) if s > 0 else np.nan


def _cvar_blocks(r: np.ndarray) -> float:
    n = len(r) // MONTH
    blocks = np.prod(1 + r[: n * MONTH].reshape(n, MONTH), axis=1) - 1
    return cvar(blocks)


def paired_bootstrap(a: pd.Series, b: pd.Series, rf: pd.Series, n_boot: int = 10_000,
                     mean_block: int = 21, seed: int = 7) -> dict:
    """Stationary block bootstrap of (Sharpe_a - Sharpe_b) and of the difference in CVaR5 tail LOSS
    (loss_a - loss_b, negative = a loses less in its worst months) on paired daily returns."""
    df = pd.concat({"a": a, "b": b, "rf": rf}, axis=1, sort=True).dropna()
    ra, rb, rr = df["a"].to_numpy(), df["b"].to_numpy(), df["rf"].to_numpy()
    rng = np.random.default_rng(seed)
    ds, dc = np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        ix = _stationary_indices(len(ra), mean_block, rng)
        ds[k] = _sharpe(ra[ix], rr[ix]) - _sharpe(rb[ix], rr[ix])
        dc[k] = _cvar_blocks(ra[ix]) - _cvar_blocks(rb[ix])
    obs_s = _sharpe(ra, rr) - _sharpe(rb, rr)
    # CVaR as a loss (positive number): d_cvar < 0 means a smaller tail loss for a, as pre-registered.
    obs_c = -(_cvar_blocks(ra) - _cvar_blocks(rb))
    dc = -dc
    return {"d_sharpe": obs_s, "d_sharpe_ci": (float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))),
            "d_cvar": obs_c, "d_cvar_ci": (float(np.percentile(dc, 2.5)), float(np.percentile(dc, 97.5))),
            "n_days": len(ra)}
