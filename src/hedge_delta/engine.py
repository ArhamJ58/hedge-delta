"""Daily backtest of a JPY investor holding USD T-bills, hedged with month-end FX forwards.

Wealth in JPY:  W_t = A_t * S_t + cash_t
  A_t     USD asset, accruing at the USD rate (lagged one day)
  N_t     USD sold forward (the hedge notional); forward MTM is settled into cash daily
  cash_t  JPY cash, accruing at the JPY rate
Forward:  F = S * exp((r_jpy - r_usd - basis) * tau), maturity = calendar month-end.
A hedge strategy only supplies the target hedge ratio h_t and when to trade.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

PIP = 0.01  # JPY per USD


@dataclass(frozen=True)
class Costs:
    trade_pips: float = 0.5   # per unit of USD notional traded
    roll_pips: float = 0.25   # per unit of USD notional rolled at month-end
    scale: float = 1.0        # multiplier for the cost sensitivity grid


@dataclass
class Market:
    """Aligned daily inputs. Rates are decimals (0.05 = 5%) and already lagged as pre-registered."""
    close: pd.Series
    r_usd: pd.Series
    r_jpy: pd.Series
    basis: float = 0.0030
    asset_return: pd.Series | None = None   # optional simple daily return of the USD asset (default: T-bill)

    def __post_init__(self):
        idx = self.close.index
        # Keep the full rate history so look-back averages at the start of the sample have data.
        days = pd.bdate_range(min(self.r_usd.index.min(), self.r_jpy.index.min(), idx.min()), idx.max())
        full_u = self.r_usd.sort_index().reindex(self.r_usd.index.union(days)).ffill().reindex(days)
        full_j = self.r_jpy.sort_index().reindex(self.r_jpy.index.union(days)).ffill().reindex(days)
        self.cost_history = (full_u - full_j + self.basis).dropna()
        self.r_usd = self.r_usd.reindex(self.r_usd.index.union(idx)).ffill().reindex(idx)
        self.r_jpy = self.r_jpy.reindex(self.r_jpy.index.union(idx)).ffill().reindex(idx)
        if self.asset_return is not None:
            self.asset_return = self.asset_return.reindex(idx).fillna(0.0)

    @property
    def cost(self) -> pd.Series:
        """Annual hedging cost to the JPY investor, decimal, on trading days."""
        return self.r_usd - self.r_jpy + self.basis

    def cost_average(self, days: int) -> pd.Series:
        """Mean cost over the previous `days` business days, known at each trading day (lagged one day)."""
        avg = self.cost_history.rolling(days, min_periods=20).mean().shift(1)
        return avg.reindex(avg.index.union(self.close.index)).ffill().reindex(self.close.index)


def month_end_flags(index: pd.DatetimeIndex) -> np.ndarray:
    """True on the last trading day of each calendar month."""
    months = index.to_period("M")
    nxt = np.r_[months[1:] != months[:-1], True]
    return np.asarray(nxt)


@dataclass
class Result:
    name: str
    frame: pd.DataFrame
    params: dict = field(default_factory=dict)


# A strategy is called each day: target(i, state) -> (h_target or None to hold, trade_now: bool)
Strategy = Callable[[int, dict], tuple]


def run(market: Market, strategy: Strategy, name: str, costs: Costs = Costs(),
        notional_usd: float = 100e6, params: dict | None = None, resize_monthly: bool = False) -> Result:
    """resize_monthly (off in the locked run): at each roll, convert all yen cash into the USD asset."""
    idx = market.close.index
    S = market.close.to_numpy(float)
    ru = market.r_usd.to_numpy(float)
    rj = market.r_jpy.to_numpy(float)
    c = market.basis
    roll = month_end_flags(idx)
    days = np.r_[0, np.diff(idx.values).astype("timedelta64[D]").astype(int)]
    ar = getattr(market, "asset_return", None)
    ar = None if ar is None else ar.reindex(idx).fillna(0.0).to_numpy(float)

    def next_month_end(ts: pd.Timestamp) -> pd.Timestamp:
        """Rolling on the last trading day of a month: new lots mature at the end of next month."""
        return ts + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(1)

    A, N, cash, h_held = notional_usd, 0.0, 0.0, 0.0
    maturity = idx[0] + pd.offsets.MonthEnd(0)
    F_prev = None
    rows = []
    state = {"h_held": 0.0}
    for i, ts in enumerate(idx):
        dt = days[i] / 365.0
        if i > 0:
            A *= (1.0 + ar[i]) if ar is not None else np.exp(ru[i - 1] * dt)
            cash *= np.exp(rj[i - 1] * dt)
        tau = max((maturity - ts).days, 0) / 365.0
        F = S[i] * np.exp((rj[i] - ru[i] - c) * tau)
        hedge_pnl = N * (F_prev - F) if F_prev is not None else 0.0
        cash += hedge_pnl
        carry_cost = N * S[i] * (ru[i] - rj[i] + c) * dt  # for reporting only
        tcost = 0.0
        if roll[i]:                                      # roll lots to the next month-end
            if N > 0:
                tcost += abs(N) * costs.roll_pips * PIP * costs.scale
            maturity = next_month_end(ts)
            tau = max((maturity - ts).days, 0) / 365.0
            if resize_monthly and i > 0:
                A += cash / S[i]
                cash = 0.0
            F = S[i] * np.exp((rj[i] - ru[i] - c) * tau)
        state.update(i=i, ts=ts, A=A, N=N, roll=bool(roll[i]), h_held=h_held)
        h_target, trade = strategy(i, state)
        if trade and h_target is not None:
            h_target = float(np.clip(h_target, 0.0, 1.0))
            new_N = h_target * A
            tcost += abs(new_N - N) * costs.trade_pips * PIP * costs.scale
            N, h_held = new_N, h_target
        cash -= tcost
        F_prev = F
        W = A * S[i] + cash
        rows.append((ts, S[i], A, N, h_held, cash, W, hedge_pnl, tcost, carry_cost))
    frame = pd.DataFrame(rows, columns=["date", "spot", "asset_usd", "hedge_usd", "h", "cash_jpy",
                                        "wealth_jpy", "hedge_pnl", "tcost", "carry_cost"]).set_index("date")
    return Result(name, frame, params or {})
