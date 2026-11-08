"""Items from the pre-registration addendum (prereg-v1.1), run after the primary result.

Reads outputs/run.pkl and never writes to it. Everything new goes to outputs/extras.pkl.
A1 Greeks breakdown, A2 10y Treasury asset, A3 SP-WW, A4 exploratory checks.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import metrics as mt
from . import strategies as st
from .engine import PIP, Costs, run
from .study import DESIGN, TEST, endpoint
from .today import forward_gamma

WW_TARGET = 0.05
WW_CLIP = (0.01, 0.15)
COST_SCALES = (1.0, 2.0, 4.0)

# Hedge ratios of nine large Japanese life insurers (share of foreign securities hedged with derivatives),
# from Bloomberg compilations of earnings reports. Period ends; years for some are inferred from the
# publication date and "six months earlier" wording in the articles.
LIFERS = pd.Series({
    "2020-03-31": 0.63,     # BNN Bloomberg, 19 Jun 2024 ("a high of 63% in March 2020")
    "2023-03-31": 0.527,    # Bloomberg Law, 1 Dec 2023 ("down from 52.7% six months ago")
    "2023-09-30": 0.478,    # Bloomberg Law, 1 Dec 2023
    "2024-03-31": 0.47,     # BNN Bloomberg, 19 Jun 2024
    "2024-09-30": 0.452,    # Bloomberg via FXStreet, 29 May 2025 ("from 45.2% six months earlier")
    "2025-03-31": 0.444,    # Bloomberg via FXStreet, 29 May 2025
})
LIFERS.index = pd.to_datetime(LIFERS.index)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- A1: Greeks breakdown ------------------------------------------------------------------
def black_put(F, K, tau, sigma):
    """Undiscounted Black put on the forward."""
    sd = sigma * np.sqrt(tau)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    return K * norm.cdf(-(d1 - sd)) - F * norm.cdf(-d1), d1


def attribution(out: dict) -> pd.DataFrame:
    """Daily breakdown of SP's hedge P&L against the reference put, in JPY per USD 1 of asset.

    Identity (exact by construction): hedge = dV - gamma - theta - vega - resid + band + mismatch.
    """
    f = out["frames"]["SP"]
    g = out["greeks"]
    mk = out["market"]
    if not g.index.equals(f.index):
        raise ValueError("greeks log and SP frame are not aligned")
    S = mk.close.to_numpy(float)
    q = (mk.r_jpy - mk.r_usd - mk.basis).to_numpy(float)
    K, tau, sig = g["strike"].to_numpy(float), g["tau"].to_numpy(float), g["sigma"].to_numpy(float)
    days = np.r_[0, np.diff(f.index.values).astype("timedelta64[D]").astype(int)]
    F = S * np.exp(q * tau)
    V, d1 = black_put(F, K, tau, sig)

    # the put alive at t-1, valued at t (old strike, old expiry, today's sigma)
    tau_old = np.maximum(np.round(tau[:-1] * 365) - days[1:], 1) / 365.0
    F_old = S[1:] * np.exp(q[1:] * tau_old)
    V_old, _ = black_put(F_old, K[:-1], tau_old, sig[1:])

    Fp, sp, tp, d1p = F[:-1], sig[:-1], tau[:-1], d1[:-1]
    gam = norm.pdf(d1p) / (Fp * sp * np.sqrt(tp))
    dF = F_old - Fp
    dt = days[1:] / 365.0
    dV = V_old - V[:-1]
    gamma = 0.5 * gam * dF**2
    theta = -0.5 * sp**2 * Fp**2 * gam * dt
    vega = Fp * norm.pdf(d1p) * np.sqrt(tp) * (sig[1:] - sp)
    h_star = norm.cdf(-d1p)

    A = f["asset_usd"].to_numpy(float)
    N = f["hedge_usd"].to_numpy(float)
    h = N[:-1] / A[:-1]
    hedge = f["hedge_pnl"].to_numpy(float)[1:] / A[:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        dF1m = np.where(h > 0, -hedge / h, 0.0)
    band = -(h - h_star) * dF
    mismatch = h * (dF - dF1m)
    resid = dV - (-h_star * dF + gamma + theta + vega)
    tcost = f["tcost"].to_numpy(float)[1:] / A[:-1]

    resets = st.quarter_resets(f.index)
    premium = np.where(resets, V, 0.0)[1:]
    return pd.DataFrame({
        "spot_prev": S[:-1], "F_prev": Fp, "dF": dF, "dt": dt, "sigma": sp, "h": h, "h_star": h_star,
        "hedge": hedge, "dV": dV, "gamma": gamma, "theta": theta, "vega": vega, "band": band,
        "mismatch": mismatch, "resid": resid, "tcost": tcost, "premium": premium,
    }, index=f.index[1:])


TERMS = ["hedge", "dV", "gamma", "theta", "vega", "band", "mismatch", "resid", "tcost", "premium"]


def annual_bp(daily: pd.DataFrame) -> pd.DataFrame:
    """Each term per calendar year, in bp of notional (yen per USD divided by the previous close)."""
    bp = daily[TERMS].div(daily["spot_prev"], axis=0) * 1e4
    out = bp.groupby(daily.index.year).sum()
    out["days"] = daily.groupby(daily.index.year).size()
    return out


def quarterly_vol(daily: pd.DataFrame) -> pd.DataFrame:
    """Realised vol of the 1-year forward in each reset quarter against the average HAR sigma."""
    r2 = (daily["dF"] / daily["F_prev"]) ** 2
    q = daily.index.to_period("Q")
    grp = pd.DataFrame({"r2": r2, "dt": daily["dt"], "sigma": daily["sigma"],
                        "gamma": daily["gamma"] / daily["spot_prev"] * 1e4,
                        "theta": daily["theta"] / daily["spot_prev"] * 1e4}).groupby(q)
    res = pd.DataFrame({"realised": np.sqrt(grp["r2"].sum() / grp["dt"].sum()), "har": grp["sigma"].mean(),
                        "gamma_bp": grp["gamma"].sum(), "theta_bp": grp["theta"].sum()})
    res.index = res.index.to_timestamp(how="end").normalize()
    return res


# --- A2: 10y Treasury asset ---------------------------------------------------------------------
def par_duration_convexity(y: np.ndarray, years: int = 10, freq: int = 2, h: float = 1e-4):
    """Modified duration and convexity of a par bond (coupon = y) at yield y."""
    y = np.asarray(y, float)
    n = years * freq

    def price(c, yy):
        k = np.arange(1, n + 1)
        disc = (1 + yy[..., None] / freq) ** (-k)
        return (c[..., None] / freq * disc).sum(-1) + disc[..., -1]

    p0, up, dn = price(y, y), price(y, y + h), price(y, y - h)
    dur = (dn - up) / (2 * h * p0)
    conv = (up + dn - 2 * p0) / (p0 * h**2)
    return dur, conv


def ust10_returns(dgs10: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Simple daily return of a 10y par Treasury: y dt - D dy + 0.5 C dy^2 (no roll-down)."""
    s = (dgs10 / 100).sort_index()
    y = s.reindex(s.index.union(index)).ffill().reindex(index).to_numpy(float)
    days = np.r_[0, np.diff(index.values).astype("timedelta64[D]").astype(int)]
    dur, conv = par_duration_convexity(y)
    dy = np.r_[0.0, np.diff(y)]
    r = np.r_[0.0, y[:-1] * days[1:] / 365.0 - dur[:-1] * dy[1:] + 0.5 * conv[:-1] * dy[1:] ** 2]
    return pd.Series(np.nan_to_num(r), index=index, name="ust10")


def ust_check(out: dict, dgs10: pd.Series, n_boot: int) -> dict:
    mk = copy.copy(out["market"])
    mk.asset_return = ust10_returns(dgs10, mk.close.index)
    params = st.SyntheticPutParams(kappa=out["kappa"])
    frames = {"SP": run(mk, st.synthetic_put(mk, out["vols"]["har"], params), "SP").frame}
    if not np.array_equal(frames["SP"]["h"].to_numpy(), out["frames"]["SP"]["h"].to_numpy()):
        raise AssertionError("SP hedge-ratio path changed with the bond asset")
    for name, h in (("H-matched", out["h_matched"]), ("H0", 0.0), ("H100", 1.0)):
        frames[name] = run(mk, st.constant(h), name).frame
    rj = mk.r_jpy
    table = pd.DataFrame({n: mt.summary(fr, rj, *TEST) for n, fr in frames.items()}).T
    return {"table": table, "endpoint": endpoint(frames["SP"], frames["H-matched"], rj, TEST, n_boot=n_boot),
            "frames": frames}


# --- A3: SP-WW ------------------------------------------------------------------------------------
def ww_constant(out: dict) -> float:
    """c such that the mean band over 2006-2015 equals 0.05 at 1x costs, on SP's locked path."""
    g, mk = out["greeks"], out["market"]
    d = g.loc[DESIGN[0]:DESIGN[1]]
    S = mk.close.reindex(d.index).to_numpy(float)
    rj = mk.r_jpy.reindex(d.index).to_numpy(float)
    rf = mk.r_usd.reindex(d.index).to_numpy(float) + mk.basis
    gam = forward_gamma(S, d["strike"].to_numpy(float), d["tau"].to_numpy(float), d["sigma"].to_numpy(float), rj, rf)
    lam = Costs().trade_pips * PIP / S
    return WW_TARGET / float(np.mean((lam * S * gam**2) ** (1 / 3)))


def synthetic_put_ww(market, sigma, params, c: float, scale: float = 1.0, bands: list | None = None):
    """SP with a Whalley-Wilmott band. Wraps the unchanged synthetic_put (band 0) and reads its log."""
    log: list = []
    inner = st.synthetic_put(market, sigma, st.SyntheticPutParams(kappa=params.kappa, vol=params.vol, band=0.0),
                             log=log)
    rj, ru = market.r_jpy.to_numpy(float), market.r_usd.to_numpy(float)
    S = market.close.to_numpy(float)

    def rule(i: int, state: dict):
        h, _ = inner(i, state)
        _, _, K, tau, s = log[-1]
        gam = float(forward_gamma(S[i], K, tau, s, rj[i], ru[i] + market.basis))
        lam = Costs().trade_pips * PIP * scale / S[i]
        b = float(np.clip(c * (lam * S[i] * gam**2) ** (1 / 3), *WW_CLIP))
        if bands is not None:
            bands.append(b)
        return h, i == 0 or abs(h - state["h_held"]) > b
    return rule


def ww_check(out: dict, n_boot: int) -> dict:
    mk = out["market"]
    c = ww_constant(out)
    params = st.SyntheticPutParams(kappa=out["kappa"])
    rows, frames, band_paths = [], {}, {}
    for scale in COST_SCALES:
        costs = Costs(scale=scale)
        bands: list = []
        f = run(mk, synthetic_put_ww(mk, out["vols"]["har"], params, c, scale, bands), "SP-WW", costs).frame
        sp = run(mk, st.synthetic_put(mk, out["vols"]["har"], params), "SP", costs).frame
        hbar = float(f["h"].loc[TEST[0]:TEST[1]].mean())
        hm = run(mk, st.constant(hbar), "Hm", costs).frame
        e = endpoint(f, hm, mk.r_jpy, TEST, n_boot=n_boot)
        s_ww, s_sp = mt.summary(f, mk.r_jpy, *TEST), mt.summary(sp, mk.r_jpy, *TEST)
        b = pd.Series(bands, index=mk.close.index)
        rows.append({"scale": scale, "h_matched": hbar, "band_mean_test": float(b.loc[TEST[0]:TEST[1]].mean()),
                     "band_mean_design": float(b.loc[DESIGN[0]:DESIGN[1]].mean()),
                     "sharpe_ww": s_ww["sharpe"], "sharpe_sp": s_sp["sharpe"],
                     "turnover_ww": s_ww["turnover"], "turnover_sp": s_sp["turnover"],
                     "tcost_bp_ww": s_ww["tcost_bp"], "tcost_bp_sp": s_sp["tcost_bp"], **e})
        frames[scale], band_paths[scale] = f, b
    return {"c": c, "table": pd.DataFrame(rows), "frames": frames, "bands": band_paths}


# --- A4: exploratory -------------------------------------------------------------------------------
def year_split(out: dict) -> pd.DataFrame:
    sp, hm = out["frames"]["SP"], out["frames"]["H-matched"]
    rj = out["market"].r_jpy
    a = mt.daily_returns(mt.window(sp, *TEST)["wealth_jpy"])
    b = mt.daily_returns(mt.window(hm, *TEST)["wealth_jpy"])
    rf = (rj.reindex(a.index).ffill() / mt.ANN).to_numpy()
    rows = []
    for yr in sorted(set(a.index.year)):
        inside = a.index.year == yr
        ra, rb = a[inside], b[inside]
        keep = ~inside
        xa, xb, xr = a.to_numpy()[keep], b.to_numpy()[keep], rf[keep]
        rows.append({
            "year": yr,
            "sp_ret": float(np.prod(1 + ra) - 1), "hm_ret": float(np.prod(1 + rb) - 1),
            "diff_pt": float((np.prod(1 + ra) - np.prod(1 + rb)) * 100),
            "loo_d_sharpe": float(mt._sharpe_rows(xa, xr) - mt._sharpe_rows(xb, xr)),
            "loo_d_cvar_pt": float((mt.cvar_loss_blocks(xa)[0] - mt.cvar_loss_blocks(xb)[0]) * 100),
        })
    return pd.DataFrame(rows).set_index("year")


def tradable_benchmark(out: dict, n_boot: int) -> dict:
    mk = out["market"]
    h_design = float(out["frames"]["SP"]["h"].loc[DESIGN[0]:DESIGN[1]].mean())
    base = run(mk, st.constant(h_design), "H-design").frame
    return {"h": h_design, **endpoint(out["frames"]["SP"], base, mk.r_jpy, TEST, n_boot=n_boot)}


def variants_vs_own(out: dict, n_boot: int) -> pd.DataFrame:
    mk = out["market"]
    rows = []
    for name in ("SP-ATM", "SP-trail", "SP-jump"):
        f = out["frames"][name]
        hbar = float(f["h"].loc[TEST[0]:TEST[1]].mean())
        base = run(mk, st.constant(hbar), "Hm").frame
        rows.append({"variant": name, "h_matched": hbar, **endpoint(f, base, mk.r_jpy, TEST, n_boot=n_boot)})
    return pd.DataFrame(rows).set_index("variant")


def power_note(out: dict) -> dict:
    """Sample length needed for the dCVaR interval to exclude zero, scaling its width by 1/sqrt(n)."""
    p = out["primary"]
    d, (lo, hi) = p["d_cvar"], p["d_cvar_ci"]
    half = (hi - d) if d < 0 else (d - lo)          # half-width on the side facing zero
    se = half / 1.96
    years = (pd.Timestamp(TEST[1]) - pd.Timestamp(TEST[0])).days / 365.25
    f50 = (1.96 * se / abs(d)) ** 2                  # point estimate stays at d: interval just clears zero
    f80 = ((1.96 + 0.8416) * se / abs(d)) ** 2       # 80% chance of clearing zero if the true gap is d
    return {"d_cvar": d, "half_width": half, "years": years, "factor_50": f50, "factor_80": f80,
            "years_50": years * f50, "years_80": years * f80}


def resized(out: dict, dgs10: pd.Series, n_boot: int) -> pd.DataFrame:
    """A4.6: SP vs its own matched constant when yen cash is folded into the USD asset at each roll."""
    params = st.SyntheticPutParams(kappa=out["kappa"])
    rows = []
    for asset in ("T-bill", "10y Treasury"):
        mk = copy.copy(out["market"])
        if asset != "T-bill":
            mk.asset_return = ust10_returns(dgs10, mk.close.index)
        sp = run(mk, st.synthetic_put(mk, out["vols"]["har"], params), "SP", resize_monthly=True).frame
        hbar = float(sp["h"].loc[TEST[0]:TEST[1]].mean())
        hm = run(mk, st.constant(hbar), "Hm", resize_monthly=True).frame
        s_sp, s_hm = mt.summary(sp, mk.r_jpy, *TEST), mt.summary(hm, mk.r_jpy, *TEST)
        lev = sp["asset_usd"] * sp["spot"] / sp["wealth_jpy"]
        rows.append({"asset": asset, "h_matched": hbar, "sharpe_sp": s_sp["sharpe"], "sharpe_hm": s_hm["sharpe"],
                     "cvar_sp": -s_sp["cvar5_month"], "cvar_hm": -s_hm["cvar5_month"],
                     "maxdd_sp": s_sp["max_dd"], "maxdd_hm": s_hm["max_dd"],
                     "sp_lev_max": float(lev.loc[TEST[0]:].max()),
                     **endpoint(sp, hm, mk.r_jpy, TEST, n_boot=n_boot)})
    return pd.DataFrame(rows).set_index("asset")


def leverage(out: dict) -> pd.DataFrame:
    """USD asset value over wealth at the end of the test period, locked accounting."""
    rows = {}
    for n in ("SP", "H-matched", "H0", "H100"):
        f = out["frames"][n].loc[TEST[0]:TEST[1]]
        lev = f["asset_usd"] * f["spot"] / f["wealth_jpy"]
        rows[n] = {"start": float(lev.iloc[0]), "end": float(lev.iloc[-1]), "max": float(lev.max())}
    return pd.DataFrame(rows).T


def lifer_context(out: dict) -> pd.DataFrame:
    h = out["frames"]["SP"]["h"]
    rows = []
    for d, v in LIFERS.items():
        six = h.loc[d - pd.DateOffset(months=6) + pd.Timedelta(days=1):d]
        rows.append({"date": d, "lifers": v, "sp_at_date": float(h.loc[:d].iloc[-1]),
                     "sp_6m_avg": float(six.mean())})
    return pd.DataFrame(rows).set_index("date")


# --- driver --------------------------------------------------------------------------------------
def run_extras(out: dict, dgs10: pd.Series, n_boot: int = 10_000) -> dict:
    daily = attribution(out)
    test = daily.loc[TEST[0]:TEST[1]]
    years = (test.index[-1] - test.index[0]).days / 365.25 + 1 / 252
    totals = (test[TERMS].div(test["spot_prev"], axis=0) * 1e4).sum() / years
    return {
        "label": {"predeclared": "pre-declared, run after the primary result (prereg-v1.1)",
                  "exploratory": "exploratory (prereg-v1.1 A4)"},
        "predeclared": {
            "attribution_daily": daily, "attribution_annual": annual_bp(daily), "attribution_test_bp_per_year": totals,
            "quarterly_vol": quarterly_vol(daily), "ust": ust_check(out, dgs10, n_boot), "ww": ww_check(out, n_boot),
        },
        "exploratory": {
            "year_split": year_split(out), "tradable": tradable_benchmark(out, n_boot),
            "variants": variants_vs_own(out, n_boot), "power": power_note(out), "lifers": lifer_context(out),
            "resized": resized(out, dgs10, n_boot), "leverage": leverage(out),
        },
    }
