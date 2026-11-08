"""results.md, results.json and strategies_daily.csv from a study run."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import charts, study

EXHIBITS = [("exhibit1_wealth_drawdown.png", "Yen wealth and drawdown, 2016 to 2026"),
            ("exhibit2_hedge_ratio.png", "USD/JPY and the SP hedge ratio, 2006 to 2026"),
            ("exhibit3_convexity.png", "21-day yen return against USD/JPY change, test period"),
            ("exhibit4_episodes.png", "Returns in the six pre-registered episodes"),
            ("exhibit5_delta_profile.png", "Hedge ratio and gamma as a function of spot"),
            ("exhibit6_robustness.png", "SP minus H-matched across robustness checks"),
            ("exhibit7_cost_of_protection.png", "Annualised hedge cost components, test period")]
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
        just = " just" if ci[1] * 100 < 0.1 else ""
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
    items.append("Interest rates are FRED series: a 3-month T-bill for USD and a monthly OECD interbank rate for JPY.")
    return items


def build_markdown(out: dict, placeholder: bool) -> str:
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

    L += ["## What this means", "", what_this_means(out), ""]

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
    L += ["", f"Win: {'yes' if out['verdict']['win'] else 'no'}.", ""]

    L += ["## Limitations", ""]
    L += [f"- {x}" for x in limitations(out)] + [""]

    L += ["## Figures", ""]
    caps = charts.captions(out)
    for k, (fn, alt) in enumerate(EXHIBITS, 1):
        L += [f"![{alt}](charts/{fn})", "", f"Figure {k}. {caps[fn]}", ""]
    L += ["Data: HistData (USD/JPY 1-minute bars), FRED (DTB3, IR3TIB01JPM156N).", ""]
    return "\n".join(L)


def write(out: dict, out_dir: Path, placeholder: bool) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "results.md"
    md.write_text(build_markdown(out, placeholder), encoding="utf-8")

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
