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


def window(frame: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Rows from the last close before `start` through `end`, so the first return is kept."""
    if start is None:
        return frame.loc[:end]
    before = frame.loc[:pd.Timestamp(start) - pd.Timedelta(days=1)]
    first = before.index[-1] if len(before) else frame.index[0]
    return frame.loc[first:end]


def summary(frame: pd.DataFrame, r_jpy: pd.Series, start=None, end=None) -> dict:
    f = window(frame, start, end)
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
        "cvar5_month": float(-cvar_loss_blocks(r.to_numpy())[0]),   # worst 5% of 21-day periods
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


def stationary_indices(n: int, n_boot: int, mean_block: int, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices, shape (n_boot, n), circular, vectorised."""
    new_block = rng.random((n_boot, n)) < 1.0 / mean_block
    new_block[:, 0] = True
    starts = rng.integers(n, size=(n_boot, n))
    pos = np.broadcast_to(np.arange(n), (n_boot, n))
    last_start = np.maximum.accumulate(np.where(new_block, pos, 0), axis=1)
    origin = np.take_along_axis(starts, last_start, axis=1)
    return (origin + pos - last_start) % n


def _sharpe_rows(r: np.ndarray, rf: np.ndarray) -> np.ndarray:
    sd = r.std(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (r - rf).mean(axis=-1) / sd * np.sqrt(ANN)


def cvar_loss_blocks(r: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Tail LOSS (positive) of non-overlapping 21-day compounded returns; works on 1-D or 2-D arrays."""
    r = np.atleast_2d(r)
    n = r.shape[1] // MONTH
    blocks = np.prod(1 + r[:, : n * MONTH].reshape(r.shape[0], n, MONTH), axis=2) - 1
    blocks.sort(axis=1)
    k = max(int(np.floor(q * n)), 1)
    return -blocks[:, :k].mean(axis=1)


def paired_bootstrap(a: pd.Series, b: pd.Series, rf: pd.Series, n_boot: int = 10_000,
                     mean_block: int = 21, seed: int = 7) -> dict:
    """Stationary block bootstrap on paired daily returns.

    d_sharpe = Sharpe(a) - Sharpe(b); d_cvar = tail loss(a) - tail loss(b), where tail loss is the
    average loss in the worst 5% of 21-day periods. d_cvar < 0 means a loses less in its worst periods.
    """
    df = pd.concat({"a": a, "b": b, "rf": rf}, axis=1, sort=True).dropna()
    ra, rb, rr = df["a"].to_numpy(), df["b"].to_numpy(), df["rf"].to_numpy()
    rng = np.random.default_rng(seed)
    ds, dc = np.empty(n_boot), np.empty(n_boot)
    chunk = 500
    for lo in range(0, n_boot, chunk):
        ix = stationary_indices(len(ra), min(chunk, n_boot - lo), mean_block, rng)
        xa, xb, xr = ra[ix], rb[ix], rr[ix]
        ds[lo:lo + len(ix)] = _sharpe_rows(xa, xr) - _sharpe_rows(xb, xr)
        dc[lo:lo + len(ix)] = cvar_loss_blocks(xa) - cvar_loss_blocks(xb)
    obs_s = float(_sharpe_rows(ra, rr) - _sharpe_rows(rb, rr))
    obs_c = float(cvar_loss_blocks(ra)[0] - cvar_loss_blocks(rb)[0])
    return {"d_sharpe": obs_s, "d_sharpe_ci": (float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))),
            "d_cvar": obs_c, "d_cvar_ci": (float(np.percentile(dc, 2.5)), float(np.percentile(dc, 97.5))),
            "n_days": len(ra)}
