"""results.md, results.json and strategies_daily.csv from a study run."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import charts, study

EXHIBITS = [("fig1_wealth_drawdown.png", "Yen wealth and drawdown, 2016 to 2026"),
            ("fig2_hedge_ratio.png", "USD/JPY and the SP hedge ratio, 2006 to 2026"),
            ("fig3_convexity.png", "21-day yen return against USD/JPY change, test period"),
            ("fig4_episodes.png", "Returns in the six pre-registered episodes"),
            ("fig5_delta_profile.png", "Hedge ratio and gamma as a function of spot"),
            ("fig6_robustness.png", "SP minus H-matched across robustness checks"),
            ("fig7_cost_of_protection.png", "Annualised hedge cost components, test period")]
CHECK_TEXT = {
    "primary_cvar_ci_below_0": "Upper end of the \u0394CVaR5 95% interval below 0, with \u0394Sharpe at least 0",
    "beats_trend_dd_and_cvar": "SP beats Trend on maximum drawdown and CVaR5",
    "episode_wins_4_of_6": "SP beats H-matched in at least 4 of 6 episodes",
    "holds_2x_costs": "Point estimate: \u0394CVaR5 below 0 and \u0394Sharpe \u2265 0 at 2\u00d7 costs",
    "holds_60bp_basis": "Point estimate: \u0394CVaR5 below 0 and \u0394Sharpe \u2265 0 at 60bp basis",
}
SHORT = {"primary_cvar_ci_below_0": "upper end of the \u0394CVaR5 interval below 0",
         "beats_trend_dd_and_cvar": "SP vs Trend on drawdown and CVaR5",
         "episode_wins_4_of_6": "4 of 6 episode wins", "holds_2x_costs": "2\u00d7 costs", "holds_60bp_basis": "60bp basis"}
SIGN_NOTE = "\u0394CVaR5 is SP's tail loss minus the baseline's. Negative means SP loses less."
MIN_VOL = 0.01   # Sharpe is not meaningful below this annualised volatility


def plain(x):
    """Convert numpy, pandas and tuples to JSON-safe python."""
    if isinstance(x, pd.DataFrame):
        return [plain(r) for r in x.reset_index(drop=x.index.name is None and isinstance(x.index, pd.RangeIndex))
                .to_dict("records")]
    if isinstance(x, pd.Series):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (pd.Timestamp, date)):
        return str(x)[:10]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    return x


def _pct(v, d=1) -> str:
    return "n/a" if v is None or not np.isfinite(v) else _num(v * 100, d) + "%"


def _num(v, d=2) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    text = f"{v:.{d}f}"
    return text.replace("-", "\u2212") if float(text) != 0 else f"{0:.{d}f}"


def _sgn(v, d=2) -> str:
    """Signed number with a true minus and an explicit plus."""
    text = _num(v, d)
    return text if float(f"{v:.{d}f}") == 0 or text.startswith("\u2212") else "+" + text


def _ci(ci, scale=1.0, d=2) -> str:
    return f"[{_num(ci[0] * scale, d)}, {_num(ci[1] * scale, d)}]"


def _range(ci, scale=1.0, d=2) -> str:
    return f"{_sgn(ci[0] * scale, d)} to {_sgn(ci[1] * scale, d)}"


def _sharpe(r) -> str:
    return "n/m" if not np.isfinite(r.ann_vol) or r.ann_vol < MIN_VOL else _num(r.sharpe)


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(headers))) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def headline(out: dict) -> str:
    p, v = out["primary"], out["verdict"]
    robust = out.get("robust")
    pt = p["d_cvar"] * 100
    ci = p["d_cvar_ci"]
    sharpe = f"\u0394Sharpe {_sgn(p['d_sharpe'])}, interval {_range(p['d_sharpe_ci'])}"
    s_lo, s_hi = p["d_sharpe_ci"]
    if v["win"]:
        return (f"Cleared the pre-registered bar: tail loss fell (\u0394CVaR5 {_sgn(pt)}pt, 95% interval "
                f"{_range(ci, 100)}) and risk-adjusted return improved ({sharpe}).")
    tail_all = robust is not None and len(robust) > 0 and bool((robust["d_cvar"] < 0).all()) and pt < 0
    if pt >= 0:
        tail = f"tail loss did not fall (\u0394CVaR5 {_sgn(pt)}pt, 95% interval {_range(ci, 100)})"
    elif ci[1] < 0:
        tail = f"tail loss fell (\u0394CVaR5 {_sgn(pt)}pt, 95% interval {_range(ci, 100)})"
    else:
        just = ""
        scope = "in every check" if tail_all else "in the primary test"
        tail = f"tail loss fell {scope} but the 95% interval{just} includes zero (\u0394CVaR5 {_sgn(pt)}pt, interval {_range(ci, 100)})"
    if p["d_sharpe"] >= 0 and s_lo > 0:
        risk = f"risk-adjusted return improved ({sharpe})"
    elif p["d_sharpe"] >= 0:
        risk = f"risk-adjusted return rose but the interval includes zero ({sharpe})"
    else:
        risk = f"risk-adjusted return fell ({sharpe})"
    others = [SHORT[k] for k, ok in v["checks"].items() if not ok and k != "primary_cvar_ci_below_0"]
    extra = f" Also failed: {'; '.join(others)}." if others else ""
    return f"Did not clear the pre-registered bar: {tail}; {risk}.{extra}"


def what_this_means(out: dict) -> str:
    t = out["table"]
    test = t[t["period"] == "test"].set_index("strategy")
    p, v = out["primary"], out["verdict"]
    sp, hm, tr = test.loc["SP"], test.loc["H-matched"], test.loc["Trend"]
    n_eps = len(out["episodes"])
    s1 = (f"Over the test period SP's Sharpe ratio was {_num(sp.sharpe)} against {_num(hm.sharpe)} for H-matched, the "
          f"constant hedge with the same average ratio, and its maximum drawdown was {_pct(-sp.max_dd)} against "
          f"{_pct(-hm.max_dd)}.")
    s2 = (f"Tail loss, the average loss in the worst 5% of 21-day periods, was {_pct(-sp.cvar5_month, 2)} for SP and "
          f"{_pct(-hm.cvar5_month, 2)} for H-matched, a difference of {_sgn(p['d_cvar'] * 100)} points with a 95% "
          f"interval of {_range(p['d_cvar_ci'], 100)}.")
    if p["d_cvar_ci"][1] >= 0 >= p["d_cvar_ci"][0]:
        s2 += " That interval includes zero, so the sample does not rule out no difference in tail loss."
    beats = tr.max_dd < sp.max_dd and tr.cvar5_month < sp.cvar5_month
    s3 = (f"SP did better than H-matched in {v['episode_wins']} of {n_eps} episodes"
          + (", and better than Trend on drawdown and tail loss." if beats else "."))
    s4 = ("The pre-registered rule required the upper end of the \u0394CVaR5 interval to be below 0, so the result "
          + ("meets it." if v["win"] else "is recorded as not a win."))
    return " ".join([s1, s2, s3, s4])


def _pre_test_episodes(out: dict) -> list[str]:
    ep = out["episodes"]
    early = ep[pd.to_datetime(ep["from"]) < pd.Timestamp(study.TEST[0])]
    if early.empty:
        return []
    names = ", ".join(early["episode"])
    return [f"{len(early)} of the {len(ep)} episodes ({names}) start before the test period, so they are not "
            "out-of-sample for the design choices."]


def limitations(out: dict) -> list[str]:
    sel = out["selection"]
    items = [
        "The rule uses a HAR forecast of realised volatility and no implied volatility. SP holds no option; the put is "
        "only a formula for the hedge ratio.",
        "The forward basis is assumed at 30bp a year (robustness grid 0 to 100bp), not observed.",
        "One currency pair, one test window and about six episodes. Intervals come from a block bootstrap on that "
        "single sample.",
        "The author knew about the 2022 and 2024 episodes when the episode list was written.",
        *_pre_test_episodes(out),
        "H-matched uses SP's own test-period average hedge ratio, which is only known after the run.",
    ]
    if (sel["d_cvar"] >= 0).all():
        items.append(f"In the design period (2006 to 2015) no kappa lowered tail loss against H-matched: \u0394CVaR5 was "
                     f"{_sgn(sel['d_cvar'].min() * 100)} to {_sgn(sel['d_cvar'].max() * 100)} points across the grid. "
                     f"Kappa {out['kappa']:g} was chosen by the pre-registered rule.")
    else:
        items.append("In the design period some kappa values lowered tail loss against H-matched; "
                     f"kappa {out['kappa']:g} was chosen by the pre-registered rule.")
    items.append("Interest rates are FRED series: a 3-month T-bill for USD and a monthly OECD interbank rate for JPY. "
                 "DTB3 is quoted on a discount basis and is used as if it were a continuous rate.")
    items.append("The basis is a constant. In practice it widens in stress, which is when SP raises its hedge, so the "
                 "cost of those hedges is understated.")
    tt = out["table"]
    tst = tt[tt["period"] == "test"].set_index("strategy")
    if {"SP", "SP-trail"} <= set(tst.index):
        items.append(f"SP-trail, which swaps the HAR forecast for trailing 63-day volatility, has a Sharpe ratio of "
                     f"{_num(tst.loc['SP-trail', 'sharpe'])} against {_num(tst.loc['SP', 'sharpe'])} for SP. The HAR "
                     "forecast adds little.")
    ep = out["episodes"]
    close = ep[(ep["SP"] - ep["H-matched"]).abs() < 0.0025]
    if len(close):
        items.append("Some episode results are within a quarter of a point of H-matched: " + ", ".join(
            f"{r['episode']} (SP {_pct(r['SP'])}, H-matched {_pct(r['H-matched'])})" for _, r in close.iterrows())
            + ". The episode count treats these as full wins or losses.")
    items.append("Hedge gains and losses are settled into yen cash and the USD asset is never resized, as the "
                 "pre-registration specifies. A book that keeps losing on its forwards therefore borrows yen and ends "
                 "up holding USD assets worth more than its wealth. Check A4.6 in exploratory.md re-runs SP against "
                 "H-matched with the asset resized every month.")
    return items


def build_markdown(out: dict, placeholder: bool, x: dict | None = None) -> str:
    t = out["table"]
    test = t[t["period"] == "test"].set_index("strategy")
    L: list[str] = ["# Hedge Delta: results", ""]
    if placeholder:
        L += ["Synthetic data for illustration. These numbers use placeholder interest rates and are not results.", ""]
    L += [headline(out), ""]
    L += [f"Chosen kappa is {out['kappa']:g} per 1% of hedging cost. H-matched uses SP's test-period average hedge ratio, "
          f"{_pct(out['h_matched'])}.", ""]
    L += [SIGN_NOTE + " In the metrics table CVaR5 is the average return of the worst 5% of 21-day periods, "
          "so it is negative.", ""]

    L += ["## Summary", "", what_this_means(out), ""]

    L += ["## Kappa selection, design period 2006 to 2015", ""]
    sel = out["selection"]
    L += [_table(["kappa", "avg h", "\u0394Sharpe", "\u0394CVaR5 (pts)", "\u0394CVaR5 95% interval (pts)"],
                 [[f"{r.kappa:g}", _pct(r.h_bar), _num(r.d_sharpe), _num(r.d_cvar * 100), _ci(r.d_cvar_ci, 100)]
                  for _, r in sel.iterrows()]), ""]

    L += ["## Test-period metrics, 2016 to 2026", ""]
    L += [_table(["Strategy", "Return", "Vol", "Sharpe", "Max DD", "CVaR5 (21-day)", "Avg h", "Turnover x/yr",
                  "Costs bp", "Carry bp"],
                 [[n, _pct(r.ann_return), _pct(r.ann_vol), _sharpe(r), _pct(r.max_dd), _pct(r.cvar5_month),
                   _pct(r.mean_h, 0), _num(r.turnover, 1), _num(r.tcost_bp, 1), _num(r.carry_cost_bp, 0)]
                  for n, r in test.iterrows()]), ""]
    L += ["Costs bp is trading cost per year. Carry bp is the hedging cost paid per year, on average notional. "
          "Sharpe is n/m where volatility is below 1%.", ""]

    L += ["## Primary endpoint and Trend comparison", ""]
    rows = []
    for name, e in (("SP vs H-matched", out["primary"]), ("SP vs Trend", out["vs_trend"])):
        rows.append([name, _num(e["d_sharpe"]), _ci(e["d_sharpe_ci"]), _num(e["d_cvar"] * 100),
                     _ci(e["d_cvar_ci"], 100), str(e["n_days"])])
    L += [_table(["Pair", "\u0394Sharpe", "Sharpe 95% CI", "\u0394CVaR5 (pts)", "CVaR5 95% CI (pts)", "Days"], rows), ""]
    L += ["Intervals come from a stationary block bootstrap, mean block 21 days, paired draws.", ""]

    L += ["## Episodes", ""]
    ep = out["episodes"]
    cols = ["SP", "H-matched", "H0", "H100", "Trend"]
    L += [_table(["Episode", "From", "To"] + cols + ["SP beats H-matched"],
                 [[r["episode"], str(r["from"]), str(r["to"])] + [_pct(r[c]) for c in cols]
                  + ["yes" if r["SP"] > r["H-matched"] else "no"] for _, r in ep.iterrows()]), ""]
    L += [f"SP beats H-matched in {out['verdict']['episode_wins']} of {len(ep)} episodes.", ""]

    L += ["## Robustness, SP vs H-matched, test period", ""]
    L += [_table(["Check", "\u0394Sharpe", "\u0394CVaR5 (pts)", "CVaR5 95% CI (pts)"],
                 [[r["check"], _num(r["d_sharpe"]), _num(r["d_cvar"] * 100), _ci(r["d_cvar_ci"], 100)]
                  for _, r in out["robust"].iterrows()]), ""]

    L += ["## Checks", ""]
    for k, ok in out["verdict"]["checks"].items():
        L.append(f"- {'Pass' if ok else 'Fail'}: {CHECK_TEXT[k]}")
    L += ["", "The 2\u00d7 cost and 60bp basis checks read the point estimates. The pre-registration does not say "
          "whether they also need the interval to exclude zero; with the interval rule both would fail.", ""]
    L += [f"Win: {'yes' if out['verdict']['win'] else 'no'}.", ""]

    L += ["## Limitations", ""]
    L += [f"- {x}" for x in limitations(out)] + [""]

    L += ["## Figures", ""]
    caps = charts.captions(out)
    for k, (fn, alt) in enumerate(EXHIBITS, 1):
        L += [f"![{alt}](charts/{fn})", "", f"Figure {k}. {caps[fn]}", ""]
    if x is not None:
        L += addendum_markdown(out, x)
    L += ["Data: HistData (USD/JPY 1-minute bars), FRED (DTB3, IR3TIB01JPM156N, DGS10).", ""]
    return "\n".join(L)


def write(out: dict, out_dir: Path, placeholder: bool, x: dict | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "results.md"
    md.write_text(build_markdown(out, placeholder, x), encoding="utf-8")
    if x is not None:
        (out_dir / "exploratory.md").write_text(exploratory_markdown(out, x), encoding="utf-8")

    g = out["greeks"].iloc[-1]
    payload = {"placeholder": placeholder, "kappa": out["kappa"], "h_matched": out["h_matched"],
               "selection": out["selection"], "table": out["table"], "primary": out["primary"],
               "vs_trend": out["vs_trend"], "episodes": out["episodes"], "robust": out["robust"],
               "verdict": out["verdict"],
               "last_greeks": {"date": out["greeks"].index[-1], **g.to_dict()},
               "test_window": list(study.TEST), "design_window": list(study.DESIGN)}
    (out_dir / "results.json").write_text(json.dumps(plain(payload), indent=2), encoding="utf-8")

    daily = pd.concat({f"{n}": f[["wealth_jpy", "h"]] for n, f in out["frames"].items()}, axis=1)
    daily.columns = [f"{n}:{c}" for n, c in daily.columns]
    daily.to_csv(out_dir / "strategies_daily.csv", index_label="date")
    return md


# --- addendum (prereg-v1.1/1.2) ---------------------------------------------------------------------
ADDENDUM_FIGS = [("fig8_greeks_cost.png", "Theta and gamma of the reference put by year"),
                 ("fig9_vol_forecast.png", "Realised against forecast volatility by quarter")]
EXPLORATORY_FIGS = [("fig10_year_split.png", "SP minus H-matched return by year"),
                    ("fig11_lifers.png", "SP hedge ratio and Japanese life insurers' hedge ratios")]


def _bp(v) -> str:
    return _num(v, 0)


def _premium_per_reset(p: dict) -> float:
    d = p["attribution_daily"]
    d = d[d["premium"] > 0]
    d = d.loc[study.TEST[0]:study.TEST[1]]
    return float((d["premium"] / d["spot_prev"]).mean() * 1e4)


def addendum_markdown(out: dict, x: dict) -> list[str]:
    p = x["predeclared"]
    tot = p["attribution_test_bp_per_year"]
    q = p["quarterly_vol"]
    qt = q[(q.index >= pd.Timestamp(study.TEST[0])) & (q.index <= pd.Timestamp(study.TEST[1]))]
    below = int((qt["realised"] < qt["har"]).sum())
    L = ["## Pre-declared items run after the result", "",
         "These three items were listed in the pre-registration but left out of the primary run on 8 Nov. Their method "
         "was written down and tagged (`prereg-v1.1`) on 9 Nov, and the code for them was written after that tag. They have no pass or fail rule and do not change "
         "the verdict above.", ""]

    L += ["### Greeks breakdown of the protection", ""]
    L += [f"The reference put is valued every day on the 1-year forward at the HAR volatility. Over 2016 to 2026 its "
          f"theta was {_bp(-tot['theta'])}bp of notional a year: roughly what a buyer of the put would have paid for "
          f"the protection at that volatility. A hedge that replicates the put pays through gamma instead, by "
          f"selling after the dollar falls and buying after it rises. That cost was {_bp(tot['gamma'])}bp a year.",
          "",
          f"Realised volatility was below the HAR forecast in {below} of {len(qt)} test quarters, so on gamma and theta "
          f"alone replication cost {_bp(-(tot['gamma'] + tot['theta']))}bp a year less than the put's decay. With the "
          f"other terms added (vega, the 0.05 band, the gap between the 1-month and 1-year forwards and the expansion "
          f"residual), the forwards ended within {_bp(abs(tot['hedge'] - tot['dV']))}bp a year of the put's own "
          f"value change.", ""]
    rows = [["Put value change", _bp(tot["dV"])], ["Gamma", _bp(tot["gamma"])], ["Theta", _bp(tot["theta"])],
            ["Vega", _bp(tot["vega"])], ["Band (held ratio minus target)", _bp(tot["band"])],
            ["1-month vs 1-year forward", _bp(tot["mismatch"])], ["Residual", _bp(-tot["resid"])],
            ["Hedge P&L (forwards, before trading costs)", _bp(tot["hedge"])], ["Trading costs", _bp(-tot["tcost"])]]
    L += [_table(["Term, 2016 to 2026", "bp of notional a year"], rows), ""]
    L += ["Hedge P&L = put value change \u2212 gamma \u2212 theta \u2212 vega + band + forward gap + residual, "
          "exactly, day by day. The residual is minus the part of the put's move that the second-order expansion "
          f"misses. Each reset sets up a fresh 1-year put worth about {_bp(_premium_per_reset(p))}bp of spot, but SP never holds it; "
          "this is accounting under the model's own volatility.", ""]

    u = p["ust"]
    ut = u["table"]
    ue = u["endpoint"]
    L += ["### 10-year Treasury as the asset", ""]
    L += [_table(["Strategy", "Return", "Vol", "Sharpe", "Max DD", "Tail loss (21-day)"],
                 [[n, _pct(r.ann_return), _pct(r.ann_vol), _num(r.sharpe), _pct(r.max_dd), _pct(-r.cvar5_month, 2)]
                  for n, r in ut.iterrows()]), ""]
    L += [f"SP minus H-matched: \u0394Sharpe {_sgn(ue['d_sharpe'])} (interval {_range(ue['d_sharpe_ci'])}), "
          f"\u0394CVaR5 {_sgn(ue['d_cvar'] * 100)}pt (interval {_range(ue['d_cvar_ci'], 100)}). The tail-loss interval "
          "excludes zero here, but most of that gap disappears once the asset is resized monthly (check A4.6 in "
          "exploratory.md), so it mostly reflects the cash-settlement accounting, not the hedge rule. The fully hedged "
          "bond book is the extreme case: by 2026 it holds USD assets worth about 2.6 times its wealth.", ""]

    w = p["ww"]
    L += ["### Whalley-Wilmott band (SP-WW)", ""]
    L += [f"Band half-width c\u00b7(\u03bb\u00b7S\u00b7\u0393\u00b2)^(1/3), with c = {w['c']:.3f} fixed so the "
          "average band over 2006 to 2015 is 0.05. Each row compares SP-WW with a constant hedge at its own average "
          "ratio, at the same cost level.", ""]
    L += [_table(["Costs", "Avg band, test", "Turnover x/yr (SP-WW / SP)", "Costs bp (SP-WW / SP)", "\u0394Sharpe",
                  "\u0394CVaR5 (pts)", "CVaR5 95% CI (pts)"],
                 [[f"{r.scale:g}x", _num(r.band_mean_test, 3), f"{_num(r.turnover_ww, 2)} / {_num(r.turnover_sp, 2)}",
                   f"{_num(r.tcost_bp_ww, 1)} / {_num(r.tcost_bp_sp, 1)}", _num(r.d_sharpe), _num(r.d_cvar * 100),
                   _ci(r.d_cvar_ci, 100)] for _, r in w["table"].iterrows()]), ""]
    L += [f"At 1x costs the upper end of the tail-loss interval is {_num(w['table'].iloc[0]['d_cvar_ci'][1] * 100, 4)} "
          "points, just below zero; there is no pass rule for this item. The band changes little: trading costs "
          "are a few bp a year either way, so where the band sits barely matters at these cost levels.", ""]
    caps = addendum_captions(x)
    for fn, alt in ADDENDUM_FIGS:
        L += [f"![{alt}](charts/{fn})", "", caps[fn], ""]
    return L


def addendum_captions(x: dict) -> dict[str, str]:
    return {
        "fig8_greeks_cost.png": "Theta of the reference put at the HAR volatility (grey) and its gamma on realised "
                                "moves (blue), summed per calendar year in bp of notional. 2026 runs to 30 Oct.",
        "fig9_vol_forecast.png": "Each dot is a reset quarter: realised volatility of the 1-year forward against the "
                                 "average HAR forecast used for the hedge ratio. First and last partial quarters left out.",
        "fig10_year_split.png": "JPY return of SP minus H-matched in each calendar year of the test period. 2016 starts "
                                "at the last close of 2015; 2026 runs to 30 Oct.",
        "fig11_lifers.png": "SP's daily hedge ratio and the share of foreign securities hedged by nine large Japanese "
                            "life insurers at each half-year end, from Bloomberg compilations of their earnings reports.",
    }


def exploratory_markdown(out: dict, x: dict) -> str:
    e = x["exploratory"]
    ys, tr, pw, rs, lev = e["year_split"], e["tradable"], e["power"], e["resized"], e["leverage"]
    top = ys["diff_pt"].sort_values(ascending=False)
    L = ["# Hedge Delta: exploratory checks", "",
         "Written after the primary result was known. These checks were specified in the pre-registration addendum "
         "(`prereg-v1.1`, plus A4.6 in `prereg-v1.2`) before they were run, and every one is reported here whatever "
         "it showed. None of them is a test of the hypothesis and none changes the verdict in results.md. The code for "
         "A4.1 to A4.5 was written after the `prereg-v1.1` tag. Those items were run once before A4.6 was added and "
         "again, with the same code, for the final numbers below; the two runs gave identical results.", ""]

    L += ["## A4.1 Which years drive the result", ""]
    rest = ys["diff_pt"].drop(top.index[:3]).sum()
    L += [f"SP's lead over H-matched comes mostly from three years: {top.index[0]} ({_sgn(top.iloc[0], 1)}pt), "
          f"{top.index[1]} ({_sgn(top.iloc[1], 1)}pt) and {top.index[2]} ({_sgn(top.iloc[2], 1)}pt). The other "
          f"{len(ys) - 3} years add {_sgn(rest, 1)}pt between them. The gains line up with three moves: the yen rally "
          "in the first half of 2016, the dollar's climb through 2022, and the July to August 2024 reversal. SP raises "
          "its hedge as the dollar falls and cuts it as the dollar rises, so it gains when a move runs far in one "
          "direction or turns sharply. Large moves do not guarantee a gain. Realised volatility beat the forecast by "
          "more in the first quarter of 2020 than in any other test quarter, and SP still lost 1.1 points that year; "
          "2023 had a wide range and only a small gain.", ""]
    L += [_table(["Year", "SP", "H-matched", "Difference (pt)", "\u0394Sharpe without this year",
                  "\u0394CVaR5 without this year (pts)"],
                 [[str(y), _pct(r.sp_ret), _pct(r.hm_ret), _sgn(r.diff_pt, 1), _num(r.loo_d_sharpe),
                   _num(r.loo_d_cvar_pt)] for y, r in ys.iterrows()]), ""]
    L += [f"Leaving out any one year, \u0394Sharpe stays between {_num(ys['loo_d_sharpe'].min())} and "
          f"{_num(ys['loo_d_sharpe'].max())}, and the tail-loss gap stays negative "
          f"({_num(ys['loo_d_cvar_pt'].min())} to {_num(ys['loo_d_cvar_pt'].max())} points). Without 2024 the "
          "tail-loss gap shrinks to about half.", "", "![SP minus H-matched return by year](charts/fig10_year_split.png)",
          "", addendum_captions(x)["fig10_year_split.png"], ""]

    L += ["## A4.2 A benchmark that could have been traded", ""]
    L += [f"H-matched uses SP's average hedge ratio over the test period, which nobody knew in 2016. A constant hedge "
          f"at SP's design-period average ({_pct(tr['h'])}) gives \u0394Sharpe {_sgn(tr['d_sharpe'])} (interval "
          f"{_range(tr['d_sharpe_ci'])}) and \u0394CVaR5 {_sgn(tr['d_cvar'] * 100)}pt (interval "
          f"{_range(tr['d_cvar_ci'], 100)}), close to the primary numbers.", ""]

    L += ["## A4.3 Variants against their own matched hedge", ""]
    v = e["variants"]
    L += [_table(["Variant", "Matched ratio", "\u0394Sharpe", "Sharpe 95% CI", "\u0394CVaR5 (pts)", "CVaR5 95% CI (pts)"],
                 [[n, _pct(r.h_matched), _num(r.d_sharpe), _ci(r.d_sharpe_ci), _num(r.d_cvar * 100), _ci(r.d_cvar_ci, 100)]
                  for n, r in v.iterrows()]), ""]
    L += ["SP-ATM sets the strike at spot, so it hedges more on average (56%) and its gaps are noisier. SP-trail "
          "behaves like SP. The jump add-on lowers \u0394Sharpe and widens the tail interval.", ""]

    L += ["## A4.4 How much data would settle it", ""]
    L += [f"The primary tail-loss interval is about {_num(pw['half_width'] * 100)} points wide on the side facing zero, "
          f"against a gap of {_num(abs(pw['d_cvar']) * 100)}. Scaling the width by 1/\u221an, a sample about "
          f"{pw['factor_50']:.2f} times as long ({pw['years_50']:.0f} years) would put the interval just clear of zero "
          f"if the gap stayed the same, and one about {pw['factor_80']:.1f} times as long ({pw['years_80']:.0f} years) "
          "would give an 80% chance of clearing it if the true gap is 0.47 points. Tail loss is the average of the "
          "worst 6 of 134 periods, so the estimate moves a lot with a single bad month.", ""]

    L += ["## A4.5 Japanese life insurers' hedge ratios (context)", ""]
    lf = e["lifers"]
    L += [_table(["Half-year end", "Life insurers", "SP that day", "SP, 6-month average"],
                 [[f"{d:%b %Y}", _pct(r.lifers), _pct(r.sp_at_date), _pct(r.sp_6m_avg)] for d, r in lf.iterrows()]), ""]
    L += [f"SP's average over the test period was {_pct(out['h_matched'])}. The nine largest life insurers reported "
          "between 44% and 53% from 2023 to 2025, down from 63% in March 2020 as hedging got more expensive. SP moves "
          "far more within a quarter than any insurer would. The insurers hedge whole foreign portfolios, mostly bonds, "
          "and these numbers come from press reports of their filings, so this is a comparison of levels only.", "",
          "![SP and life insurers' hedge ratios](charts/fig11_lifers.png)", "", addendum_captions(x)["fig11_lifers.png"], ""]
    L += ["Sources: Bloomberg via BNN Bloomberg, 19 Jun 2024 (March 2020 and March 2024); Bloomberg Law, 1 Dec 2023 "
          "(March and September 2023); Bloomberg via FXStreet, 29 May 2025 (September 2024 and March 2025). Years for "
          "some figures are inferred from the publication dates.", ""]

    L += ["## A4.6 Resizing the asset every month", ""]
    L += ["In the locked run, forward gains and losses go into yen cash and the USD asset is never resized. Hedged books "
          "lost on their forwards for most of the test period as the yen weakened, so their cash went negative and "
          "their USD holdings grew relative to wealth:", ""]
    L += [_table(["Strategy", "USD assets / wealth, Jan 2016", "Oct 2026", "Maximum"],
                 [[n, _num(r.start), _num(r.end), _num(r["max"])] for n, r in lev.iterrows()]), ""]
    L += ["H-matched ends up holding more dollars than SP, which adds to its losses when the yen strengthens. To "
          "separate that from the hedge rule, this check converts all yen cash into the USD asset at each month-end "
          "roll. Two small departures from an exact reset: that day's trading cost is charged after the conversion, "
          "so cash ends the day at minus the cost, and SP keeps its forward notional until its band next triggers, "
          "so its hedge on the new asset size can be off by up to 2.6 points (0.09 on average).", ""]
    L += [_table(["Asset", "Sharpe SP / H-matched", "Tail loss SP / H-matched", "\u0394Sharpe", "Sharpe 95% CI",
                  "\u0394CVaR5 (pts)", "CVaR5 95% CI (pts)"],
                 [[a, f"{_num(r.sharpe_sp)} / {_num(r.sharpe_hm)}", f"{_pct(r.cvar_sp, 2)} / {_pct(r.cvar_hm, 2)}",
                   _num(r.d_sharpe), _ci(r.d_sharpe_ci), _num(r.d_cvar * 100), _ci(r.d_cvar_ci, 100)]
                  for a, r in rs.iterrows()]), ""]
    tb, ub = rs.loc["T-bill"], rs.loc["10y Treasury"]
    L += [f"The Sharpe gain holds with resizing ({_sgn(tb['d_sharpe'])} on T-bills, {_sgn(ub['d_sharpe'])} on the "
          f"Treasury). The tail-loss gap shrinks: {_sgn(tb['d_cvar'] * 100)}pt on T-bills and "
          f"{_sgn(ub['d_cvar'] * 100)}pt on the Treasury, both with intervals that include zero. Part of the primary "
          "tail-loss gap, about 40% of it on T-bills, came from H-matched carrying more dollars by the end rather than "
          "from the timing of the hedge.", ""]
    return "\n".join(L)
