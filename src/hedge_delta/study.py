"""The pre-registered study: choose kappa on 2006-2015, then run everything once."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as mt
from . import strategies as st
from .engine import Costs, Market, run
from .vol import har_forecast, to_sigma, trailing_vol

DESIGN = ("2006-01-01", "2015-12-31")
TEST = ("2016-01-01", "2026-10-30")
KAPPAS = (0.01, 0.02, 0.03)
BASES = (0.0, 0.0030, 0.0060, 0.0100)
PRIMARY_BASIS = 0.0030
COST_SCALES = (1.0, 2.0, 4.0)
EPISODES = [("GFC", "2007-07-01", "2008-12-31"), ("Tohoku", "2011-03-01", "2011-03-31"),
            ("2016 risk-off", "2015-12-01", "2016-06-30"), ("Oct 2022 intervention", "2022-10-21", "2023-01-31"),
            ("Aug 2024 unwind", "2024-07-10", "2024-08-05"), ("Apr 2025 tariffs", "2025-04-02", "2025-04-22")]


def lagged(rule):
    """Next-close execution: act on yesterday's decision."""
    memo = {"prev": (None, False)}

    def wrapped(i, state):
        today = rule(i, state)
        out = today if i == 0 else memo["prev"]
        memo["prev"] = today
        return out
    return wrapped


def vol_inputs(daily: pd.DataFrame) -> dict[str, pd.Series]:
    har = to_sigma(har_forecast(daily["rv"]))
    return {"har": har, "trail": trailing_vol(daily["close"])}


def endpoint(sp: pd.DataFrame, base: pd.DataFrame, r_jpy: pd.Series, period, n_boot=2000) -> dict:
    a = mt.daily_returns(sp["wealth_jpy"].loc[period[0]:period[1]])
    b = mt.daily_returns(base["wealth_jpy"].loc[period[0]:period[1]])
    rf = (r_jpy.reindex(a.index).ffill() / mt.ANN)
    return mt.paired_bootstrap(a, b, rf, n_boot=n_boot)


def run_all(daily: pd.DataFrame, r_usd: pd.Series, r_jpy: pd.Series, out_dir: Path | None = None,
            n_boot: int = 10_000) -> dict:
    close = daily["close"].loc["2006-01-01":TEST[1]]
    vols = vol_inputs(daily)
    market = Market(close, r_usd, r_jpy, basis=PRIMARY_BASIS)
    rj = market.r_jpy

    def sp(params, mkt=market, costs=Costs(), lag=False, log=None):
        rule = st.synthetic_put(mkt, vols[params.vol], params, log=log)
        return run(mkt, lagged(rule) if lag else rule, "SP", costs, params=vars(params)).frame

    # 1. Choose kappa on the design period against the design-period mean-matched hedge.
    selection = []
    for k in KAPPAS:
        f = sp(st.SyntheticPutParams(kappa=k))
        h_bar = float(f["h"].loc[DESIGN[0]:DESIGN[1]].mean())
        base = run(market, st.constant(h_bar), "H-matched-design").frame
        e = endpoint(f, base, rj, DESIGN, n_boot=min(n_boot, 2000))
        selection.append({"kappa": k, "h_bar": h_bar, **e})
    sel = pd.DataFrame(selection)
    ok = sel[sel["d_sharpe"] >= 0]
    kappa = float((ok.loc[ok["d_cvar"].idxmin()] if len(ok) else sel.loc[sel["d_sharpe"].idxmax()])["kappa"])

    # 2. Primary run and all pre-declared variants.
    params = st.SyntheticPutParams(kappa=kappa)
    greeks_log: list = []
    frames = {"SP": sp(params, log=greeks_log)}
    frames["SP-ATM"] = sp(replace(params, kappa=0.0))
    frames["SP-trail"] = sp(replace(params, vol="trail"))
    frames["SP-jump"] = sp(replace(params, jump=True))
    h_matched = float(frames["SP"]["h"].loc[TEST[0]:TEST[1]].mean())
    for name, rule in {"H0": st.constant(0.0), "H50": st.constant(0.5), "H100": st.constant(1.0),
                       "H-matched": st.constant(h_matched), "Cheap-hedge": st.cheap_hedge(market),
                       "Trend": st.trend(market)}.items():
        frames[name] = run(market, rule, name).frame

    rows = []
    for name, f in frames.items():
        for label, period in (("design", DESIGN), ("test", TEST)):
            rows.append({"strategy": name, "period": label, **mt.summary(f, rj, *period)})
    table = pd.DataFrame(rows)

    primary = endpoint(frames["SP"], frames["H-matched"], rj, TEST, n_boot=n_boot)
    vs_trend = endpoint(frames["SP"], frames["Trend"], rj, TEST, n_boot=n_boot)

    episodes = pd.DataFrame([{"episode": e, "from": a, "to": b,
                              **{n: mt.episode_return(frames[n], a, b) for n in frames}} for e, a, b in EPISODES])

    # 3. Robustness: costs, basis, next-close execution (SP vs H-matched, test period).
    robust = []
    for scale in COST_SCALES:
        c = Costs(scale=scale)
        f = sp(params, costs=c)
        hm = run(market, st.constant(float(f["h"].loc[TEST[0]:TEST[1]].mean())), "Hm", c).frame
        robust.append({"check": f"costs x{scale:g}", **endpoint(f, hm, rj, TEST, n_boot=min(n_boot, 2000))})
    for b in BASES:
        mk = Market(close, r_usd, r_jpy, basis=b)
        f = sp(params, mkt=mk)
        hm = run(mk, st.constant(float(f["h"].loc[TEST[0]:TEST[1]].mean())), "Hm").frame
        robust.append({"check": f"basis {b * 1e4:.0f}bp", **endpoint(f, hm, mk.r_jpy, TEST, n_boot=min(n_boot, 2000))})
    f = sp(params, lag=True)
    hm = run(market, st.constant(float(f["h"].loc[TEST[0]:TEST[1]].mean())), "Hm").frame
    robust.append({"check": "next-close execution", **endpoint(f, hm, rj, TEST, n_boot=min(n_boot, 2000))})
    robust = pd.DataFrame(robust)

    greeks = pd.DataFrame(greeks_log, columns=["date", "h_target", "strike", "tau", "sigma"]).set_index("date")
    out = {"kappa": kappa, "selection": sel, "h_matched": h_matched, "frames": frames, "table": table,
           "primary": primary, "vs_trend": vs_trend, "episodes": episodes, "robust": robust,
           "greeks": greeks, "market": market, "vols": vols}
    out["verdict"] = verdict(out)
    return out


def verdict(out: dict) -> dict:
    p, t = out["primary"], out["table"]
    test = t[t["period"] == "test"].set_index("strategy")
    eps = out["episodes"]
    ep_wins = int((eps["SP"] > eps["H-matched"]).sum())
    rb = out["robust"].set_index("check")
    checks = {
        "primary_cvar_ci_below_0": p["d_cvar_ci"][1] < 0 and p["d_sharpe"] >= 0,
        "beats_trend_dd_and_cvar": test.loc["SP", "max_dd"] > test.loc["Trend", "max_dd"]
        and test.loc["SP", "cvar5_month"] > test.loc["Trend", "cvar5_month"],
        "episode_wins_4_of_6": ep_wins >= 4,
        "holds_2x_costs": rb.loc["costs x2", "d_cvar"] < 0 and rb.loc["costs x2", "d_sharpe"] >= 0,
        "holds_60bp_basis": rb.loc["basis 60bp", "d_cvar"] < 0 and rb.loc["basis 60bp", "d_sharpe"] >= 0,
    }
    return {"win": all(checks.values()), "checks": checks, "episode_wins": ep_wins}
