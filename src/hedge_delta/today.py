"""Today's hedge ratio and Greeks for the SP rule, and a one-page HTML."""
from __future__ import annotations

import html
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd

from . import gk
from .strategies import COST_LOOKBACK, STRIKE_CAP
from .style import AMBER, INK, NAVY, SHADE, SIGNATURE, SOURCE, STEEL, SYNTH_PREFIX, TEXT_2

NOTIONAL = 100e6
SPOT_SHOCKS = (-0.10, -0.05, 0.0, 0.05, 0.10)
VOL_MULTS = (0.7, 1.0, 1.3)


def snapshot(spot: float, r_usd: float, r_jpy: float, basis: float, sigma: float, strike: float | None,
             tau: float, kappa: float, cost63: float | None, date: str | None = None,
             placeholder: bool = False) -> dict:
    """Rates are decimals. The USD leg carries the basis, as in the backtest: r_f = r_usd + basis."""
    cost_now = r_usd - r_jpy + basis
    cost = max(cost63 if cost63 is not None else cost_now, 0.0)
    moneyness = min(STRIKE_CAP, kappa * cost * 100)
    K = float(strike) if strike is not None else spot * (1 - moneyness)
    rf = r_usd + basis

    def hedge(s, sg):
        return float(np.clip(-gk.put_forward_delta(s, K, tau, sg, r_jpy, rf), 0.0, 1.0))

    h = hedge(spot, sigma)
    spot_delta = float(-gk.put_spot_delta(spot, K, tau, sigma, r_jpy, rf))
    pa_delta = float(-gk.put_premium_adjusted_delta(spot, K, tau, sigma, r_jpy, rf))
    gam = float(gk.gamma(spot, K, tau, sigma, r_jpy, rf))
    vega = float(gk.vega(spot, K, tau, sigma, r_jpy, rf))
    theta = float(gk.put_theta(spot, K, tau, sigma, r_jpy, rf))
    prem = float(gk.put(spot, K, tau, sigma, r_jpy, rf))
    grid = [{"spot_move": m, "spot": spot * (1 + m),
             "h": [hedge(spot * (1 + m), sigma * v) for v in VOL_MULTS]} for m in SPOT_SHOCKS]
    return {
        "date": date or str(_date.today()), "placeholder": placeholder,
        "inputs": {"spot": spot, "r_usd": r_usd, "r_jpy": r_jpy, "basis": basis, "sigma": sigma, "strike": K,
                   "strike_moneyness": 1 - K / spot, "tau": tau, "kappa": kappa, "cost63": cost},
        "hedge_ratio": h, "notional_usd": NOTIONAL, "hedge_usd": h * NOTIONAL,
        "greeks": {
            "forward_delta": h, "spot_delta": spot_delta, "premium_adjusted_delta": pa_delta,
            "gamma_per_yen": gam,                                  # delta per 1 yen, per USD of notional
            "gamma_usd_per_yen": gam * NOTIONAL,                   # USD of extra hedge per 1 yen fall
            "vega_jpy_per_volpt": vega / 100 * NOTIONAL,
            "theta_jpy_per_day": theta / 365 * NOTIONAL,
            "premium_jpy": prem * NOTIONAL, "premium_pct_notional": prem / spot,
        },
        "carry": {"cost_now_bp": cost_now * 1e4, "hedge_cost_bp_per_yr": h * cost_now * 1e4,
                  "full_hedge_bp_per_yr": cost_now * 1e4,
                  "hedge_cost_jpy_per_yr": h * cost_now * NOTIONAL * spot},
        "vol_mults": list(VOL_MULTS), "scenarios": grid,
    }


def from_history(out: dict) -> dict:
    """Inputs for snapshot() from the last row of a study run (placeholder flag is the caller's)."""
    mk, g = out["market"], out["greeks"].iloc[-1]
    cost63 = mk.cost.rolling(COST_LOOKBACK, min_periods=20).mean().shift(1).clip(lower=0).iloc[-1]
    return {"spot": float(mk.close.iloc[-1]), "r_usd": float(mk.r_usd.iloc[-1]), "r_jpy": float(mk.r_jpy.iloc[-1]),
            "basis": float(mk.basis), "sigma": float(g["sigma"]), "strike": float(g["strike"]),
            "tau": float(g["tau"]), "kappa": float(out["kappa"]),
            "cost63": float(cost63) if np.isfinite(cost63) else None, "date": str(mk.close.index[-1].date())}


# ---------------------------------------------------------------------------------------
def _f(v, d=2) -> str:
    return f"{v:,.{d}f}".replace("-", "−")


def _tbl(headers, rows, cls="") -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def render_html(snap: dict, path: Path) -> Path:
    i, g, c = snap["inputs"], snap["greeks"], snap["carry"]
    ph = snap["placeholder"]
    inputs = _tbl(["Input", "Value"], [
        ["Spot, JPY per USD", _f(i["spot"], 2)], ["Strike", f"{_f(i['strike'], 2)} ({_f(i['strike_moneyness'] * 100, 1)}% below spot)"],
        ["Remaining tenor, years", _f(i["tau"], 3)], ["Volatility", f"{_f(i['sigma'] * 100, 1)}%"],
        ["USD rate", f"{_f(i['r_usd'] * 100, 2)}%"], ["JPY rate", f"{_f(i['r_jpy'] * 100, 2)}%"],
        ["Basis", f"{_f(i['basis'] * 1e4, 0)}bp"], ["63-day hedging cost", f"{_f(i['cost63'] * 100, 2)}%"],
        ["Kappa", f"{i['kappa']:g}"]])
    greeks = _tbl(["Measure", "Value"], [
        ["SP hedge ratio (forward delta)", f"<b>{_f(g['forward_delta'] * 100, 1)}%</b>"],
        ["Hedge notional, USD", _f(snap["hedge_usd"], 0)],
        ["Spot delta", f"{_f(g['spot_delta'] * 100, 1)}%"],
        ["Premium-adjusted delta", f"{_f(g['premium_adjusted_delta'] * 100, 1)}%"],
        ["Gamma, USD hedge added per 1 yen fall", _f(g["gamma_usd_per_yen"], 0)],
        ["Vega per vol point, JPY", _f(g["vega_jpy_per_volpt"], 0)],
        ["Theta per day, JPY", _f(g["theta_jpy_per_day"], 0)],
        ["Put premium, JPY (not paid; reference)", f"{_f(g['premium_jpy'], 0)} ({_f(g['premium_pct_notional'] * 100, 2)}% of notional)"]])
    carry = _tbl(["Carry", "Value"], [
        ["Hedging cost, full hedge vs unhedged", f"{_f(c['full_hedge_bp_per_yr'], 0)}bp a year"],
        ["At the SP hedge ratio", f"{_f(c['hedge_cost_bp_per_yr'], 0)}bp a year"],
        ["At the SP hedge ratio, JPY", f"{_f(c['hedge_cost_jpy_per_yr'], 0)} a year"]])
    vm = snap["vol_mults"]
    scen = _tbl(["Spot move", "Spot"] + [f"Vol x{m:g}" for m in vm],
                [[f"{m['spot_move'] * 100:+.0f}%".replace("-", "−"), _f(m["spot"], 2)]
                 + [f"{_f(x * 100, 0)}%" for x in m["h"]] for m in snap["scenarios"]], "grid")
    tag = '<span class="tag">SYNTHETIC DATA</span>' if ph else ""
    src = (SYNTH_PREFIX if ph else "") + SOURCE
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hedge Delta | USD/JPY | {html.escape(snap['date'])}</title>
<style>
body{{background:#fff;color:{INK};font-family:Arial,Helvetica,sans-serif;font-size:13px;margin:0}}
.page{{max-width:760px;margin:0 auto;padding:24px 20px}}
h1{{font-size:20px;margin:0 0 4px}} .units{{color:{STEEL};margin:0 0 10px}}
.rule{{border:0;border-top:1px solid {INK};margin:0 0 14px}}
.tag{{float:right;font-size:10px;color:{STEEL};border:1px solid {STEEL};padding:3px 6px}}
h2{{font-size:13px;margin:18px 0 6px;color:{NAVY}}}
table{{border-collapse:collapse;width:100%;font-size:12px}}
th,td{{padding:4px 8px;border-bottom:1px solid #D9DCE0;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
th{{color:{TEXT_2};font-weight:bold;border-bottom:1px solid {INK}}}
.big{{font-size:34px;font-weight:bold;color:{NAVY};margin:6px 0 0}}
.grid td:nth-child(2),.grid th:nth-child(2){{color:{TEXT_2}}}
.grid tbody tr:nth-child(3) td{{background:{SHADE}}}
.cols{{display:flex;gap:24px;flex-wrap:wrap}} .cols>div{{flex:1 1 320px}}
.foot{{color:{STEEL};font-size:11px;margin-top:22px;display:flex;justify-content:space-between;gap:12px}}
.note{{color:{TEXT_2};font-size:11px;margin-top:6px}}
</style></head><body><div class="page">
{tag}<h1>Hedge Delta | USD/JPY | {html.escape(snap['date'])}</h1>
<p class="units">Hedge ratio and Greeks of the rolling 1Y USD/JPY put, per USD 100m of USD assets, yen terms</p>
<hr class="rule">
<div class="big">{_f(g['forward_delta'] * 100, 0)}% hedged</div>
<p class="note">Sell {_f(snap['hedge_usd'] / 1e6, 1)}m USD forward against {_f(snap['notional_usd'] / 1e6, 0)}m. Costing {_f(c['hedge_cost_bp_per_yr'], 0)}bp a year against staying unhedged.</p>
<div class="cols"><div><h2>Inputs</h2>{inputs}</div><div><h2>Greeks</h2>{greeks}</div></div>
<h2>Carry</h2>{carry}
<h2>Hedge ratio after the move, same strike and tenor</h2>{scen}
<p class="note">Rows are spot moves, columns are volatility multiples. The ratio is the forward delta, clipped to 0 to 100%.</p>
<div class="foot"><span>{html.escape(src)}</span><span style="color:{AMBER}">{html.escape(SIGNATURE)}</span></div>
</div></body></html>"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
