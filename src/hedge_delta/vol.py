"""Volatility inputs. Every forecast for day t uses data up to t-1 only."""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252
HORIZON = 21
VOL_FLOOR, VOL_CAP = 0.05, 0.25
MIN_HISTORY = 250


def har_features(rv: pd.Series) -> pd.DataFrame:
    rv = rv.astype(float)
    return pd.DataFrame({"d": rv, "w": rv.rolling(5, min_periods=4).mean(), "m": rv.rolling(22, min_periods=18).mean()})


def har_forecast(rv: pd.Series) -> pd.Series:
    """Forecast of mean daily RV over the next 21 days, made at the close of each day.

    HAR(1, 5, 22), expanding-window OLS refit on the first trading day of each month using
    only pairs whose target window has already ended. The value stamped on day t uses
    information up to and including day t; the strategy applies it on day t+1.
    """
    rv = rv.dropna()
    x = har_features(rv)
    target = rv[::-1].rolling(HORIZON, min_periods=HORIZON).mean()[::-1].shift(-1)  # mean RV over t+1..t+21
    out = pd.Series(np.nan, index=rv.index)
    months = rv.index.to_period("M")
    coef = None
    for i, ts in enumerate(rv.index):
        if i == 0 or months[i] != months[i - 1] or coef is None:
            usable = (x.index <= ts) & x.notna().all(axis=1).to_numpy()
            # target known only if its window ended by ts
            ends = np.arange(len(rv)) + HORIZON
            known = usable & (ends <= i) & target.notna().to_numpy()
            if known.sum() >= MIN_HISTORY:
                design = np.column_stack([np.ones(known.sum()), x[known].to_numpy()])
                coef, *_ = np.linalg.lstsq(design, target[known].to_numpy(), rcond=None)
        if coef is not None and x.iloc[i].notna().all():
            out.iloc[i] = max(float(coef @ np.r_[1.0, x.iloc[i].to_numpy()]), 1e-8)
    return out


def to_sigma(daily_var: pd.Series) -> pd.Series:
    return np.sqrt(ANN * daily_var).clip(VOL_FLOOR, VOL_CAP)


def trailing_vol(close: pd.Series, window: int = 63) -> pd.Series:
    r = np.log(close).diff()
    return (r.rolling(window, min_periods=window // 2).std() * np.sqrt(ANN)).clip(VOL_FLOOR, VOL_CAP)
