"""results.md, results.json and strategies_daily.csv from a study run."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import study

EXHIBITS = [("exhibit1_hedge_ratio.png", "Exhibit 1: hedge ratio and USD/JPY with the pre-registered episodes"),
            ("exhibit2_tail_vs_carry.png", "Exhibit 2: tail risk against return, test period"),
            ("exhibit3_episodes.png", "Exhibit 3: episode returns"),
            ("exhibit4_delta_profile.png", "Exhibit 4: hedge ratio and gamma as a function of spot"),
            ("exhibit5_robustness.png", "Exhibit 5: tail difference across robustness checks")]
CHECK_TEXT = {
    "primary_cvar_ci_below_0": "Primary endpoint: CVaR5 difference vs H-matched has its 95% interval past zero in the required direction, and the Sharpe difference is at least 0",
    "beats_trend_dd_and_cvar": "SP beats Trend on maximum drawdown and CVaR5",
    "episode_wins_4_of_6": "SP beats H-matched in at least 4 of 6 episodes",
    "holds_2x_costs": "Primary endpoint still holds at 2x costs",
    "holds_60bp_basis": "Primary endpoint still holds at 60bp basis",
}


SHORT = {"primary_cvar_ci_below_0": "the primary endpoint", "beats_trend_dd_and_cvar": "SP vs Trend on drawdown and CVaR5",
         "episode_wins_4_of_6": "4 of 6 episode wins", "holds_2x_costs": "2x costs", "holds_60bp_basis": "60bp basis"}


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


def _ci(ci, scale=1.0, d=2) -> str:
    return f"[{_num(ci[0] * scale, d)}, {_num(ci[1] * scale, d)}]"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(headers))) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def headline(out: dict) -> str:
    p, v = out["primary"], out["verdict"]
    core = (f"against the matched constant hedge over the test period the Sharpe difference is {_num(p['d_sharpe'])} "
            f"(95% interval {_ci(p['d_sharpe_ci'])}) and the monthly CVaR5 difference is "
            f"{_num(p['d_cvar'] * 100)} points (95% interval {_ci(p['d_cvar_ci'], 100)}).")
    if v["win"]:
        return f"SP meets the pre-registered win rule: {core}"
    failed = [SHORT[k] for k, ok in v["checks"].items() if not ok]
    return (f"SP does not meet the pre-registered win rule, so this is a null: {core} "
            f"Failed: {'; '.join(failed)}.")


def build_markdown(out: dict, placeholder: bool) -> str:
    t = out["table"]
    test = t[t["period"] == "test"].set_index("strategy")
    L: list[str] = ["# Hedge Delta: results", ""]
    if placeholder:
        L += ["Synthetic data for illustration. These numbers use placeholder interest rates and are not results.", ""]
    L += [headline(out), ""]
    L += [f"Chosen kappa is {out['kappa']:g} per 1% of hedging cost. H-matched uses SP's test-period average hedge ratio, "
          f"{_pct(out['h_matched'])}.", ""]
    L += ["Sign convention: in the tables CVaR5 is the average return of the worst 5% of months (negative). "
          "The ΔCVaR5 endpoint is the difference in tail LOSS, SP minus baseline, so below 0 means SP loses less "
          "in its worst months.", ""]

    L += ["## Kappa selection, design period 2006 to 2015", ""]
    sel = out["selection"]
    L += [_table(["kappa", "avg h", "d Sharpe", "d CVaR5 (pts)", "CVaR5 95% interval (pts)"],
                 [[f"{r.kappa:g}", _pct(r.h_bar), _num(r.d_sharpe), _num(r.d_cvar * 100),
                   _ci(r.d_cvar_ci, 100)] for r in sel.itertuples()]), ""]

    L += ["## Test-period metrics, 2016 to 2026", ""]
    L += [_table(["Strategy", "Return", "Vol", "Sharpe", "Max DD", "CVaR5 (month)", "Avg h", "Turnover", "Costs bp", "Carry bp"],
                 [[n, _pct(r.ann_return), _pct(r.ann_vol), _num(r.sharpe), _pct(r.max_dd), _pct(r.cvar5_month),
                   _pct(r.mean_h, 0), _num(r.turnover, 1), _num(r.tcost_bp, 1), _num(r.carry_cost_bp, 0)]
                  for n, r in test.iterrows()]), ""]
    L += ["Costs bp is trading cost per year. Carry bp is the hedging cost paid per year, on average notional.", ""]

    L += ["## Primary endpoint and Trend comparison", ""]
    rows = []
    for name, e in (("SP vs H-matched", out["primary"]), ("SP vs Trend", out["vs_trend"])):
        rows.append([name, _num(e["d_sharpe"]), _ci(e["d_sharpe_ci"]), _num(e["d_cvar"] * 100),
                     _ci(e["d_cvar_ci"], 100), str(e["n_days"])])
    L += [_table(["Pair", "d Sharpe", "Sharpe 95% CI", "d CVaR5 (pts)", "CVaR5 95% CI (pts)", "Days"], rows), ""]
    L += ["Intervals come from a stationary block bootstrap, mean block 21 days, paired draws.", ""]

    L += ["## Episodes", ""]
    ep = out["episodes"]
    cols = ["SP", "H-matched", "H0", "H100", "Trend"]
    L += [_table(["Episode", "From", "To"] + cols + ["SP beats H-matched"],
                 [[r.episode, r._2, r.to] + [_pct(getattr(r, c) if hasattr(r, c) else ep.loc[i, c]) for c in cols]
                  + ["yes" if ep.loc[i, "SP"] > ep.loc[i, "H-matched"] else "no"]
                  for i, r in zip(ep.index, ep.itertuples())]), ""]
    L += [f"SP beats H-matched in {out['verdict']['episode_wins']} of {len(ep)} episodes.", ""]

    L += ["## Robustness, SP vs H-matched, test period", ""]
    L += [_table(["Check", "d Sharpe", "d CVaR5 (pts)", "CVaR5 95% CI (pts)"],
                 [[r.check, _num(r.d_sharpe), _num(r.d_cvar * 100), _ci(r.d_cvar_ci, 100)] for r in out["robust"].itertuples()]), ""]

    L += ["## Checks", ""]
    for k, ok in out["verdict"]["checks"].items():
        L.append(f"- {'Pass' if ok else 'Fail'}: {CHECK_TEXT[k]}")
    L += ["", f"Win: {'yes' if out['verdict']['win'] else 'no'}.", ""]

    L += ["## Exhibits", ""]
    for fn, alt in EXHIBITS:
        L += [f"![{alt}](charts/{fn})", ""]
    L += ["Source: HistData, FRED, Hedge Delta calculations. Hedge Delta | Arham Jain", ""]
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
