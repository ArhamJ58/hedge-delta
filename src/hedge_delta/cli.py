"""python -m hedge_delta <build-fx | run | today>"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
FX = DATA / "usdjpy_daily.parquet"
FRED = DATA / "fred"
OUT = Path("outputs")


def cmd_build_fx(args) -> int:
    from . import fxdata
    zips = sorted(Path(args.histdata_dir).glob("*.zip"))
    if not zips:
        print(f"No .zip files in {args.histdata_dir}", file=sys.stderr)
        return 1
    daily = fxdata.build_daily(zips)
    FX.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(FX)
    print(f"Wrote {FX}: {len(daily)} days, {daily.index[0]:%Y-%m-%d} to {daily.index[-1]:%Y-%m-%d}")
    return 0


def _rates(daily: pd.DataFrame, placeholder: bool):
    if placeholder:
        idx = daily.index
        return pd.Series(np.where(idx.year < 2016, 0.02, 0.035), idx), pd.Series(0.0, idx)
    from . import rates
    return rates.usd_rate(FRED), rates.jpy_rate(FRED)


def cmd_run(args) -> int:
    from . import charts, report, study
    daily = pd.read_parquet(FX)
    r_usd, r_jpy = _rates(daily, args.placeholder_rates)
    out = study.run_all(daily, r_usd, r_jpy, n_boot=args.n_boot)
    OUT.mkdir(parents=True, exist_ok=True)
    charts.make_all(out, OUT, args.placeholder_rates)
    md = report.write(out, OUT, args.placeholder_rates)
    print(f"Wrote {md}")
    print(report.headline(out))
    return 0


def cmd_today(args) -> int:
    from . import study, today
    placeholder = False
    daily = pd.read_parquet(FX) if FX.exists() else None

    def pick(value, fallback, name):
        nonlocal placeholder
        if value is not None:
            return value
        if fallback is None:
            placeholder = True
            print(f"Warning: no {name} given or cached, using a placeholder", file=sys.stderr)
        return fallback

    cached_usd = cached_jpy = None
    if args.r_usd is None or args.r_jpy is None:
        try:
            from . import rates
            cached_usd = float(rates.usd_rate(FRED).dropna().iloc[-1]) if args.r_usd is None else None
            cached_jpy = float(rates.jpy_rate(FRED).dropna().iloc[-1]) if args.r_jpy is None else None
        except Exception:
            pass
    r_usd = pick(args.r_usd, cached_usd, "USD rate")
    r_jpy = pick(args.r_jpy, cached_jpy, "JPY rate")
    r_usd = 0.035 if r_usd is None else r_usd
    r_jpy = 0.0 if r_jpy is None else r_jpy
    sigma = args.sigma
    if sigma is None:
        sigma = float(study.vol_inputs(daily)["har"].dropna().iloc[-1]) if daily is not None else 0.10
    kappa = args.kappa
    if kappa is None:
        try:
            kappa = float(json.loads((OUT / "results.json").read_text())["kappa"])
        except Exception:
            kappa = 0.02
    snap = today.snapshot(args.spot, r_usd, r_jpy, args.basis, sigma, args.strike, args.tau, kappa, None,
                          date=args.date, placeholder=placeholder)
    path = today.render_html(snap, OUT / "today.html")
    print(f"Wrote {path}: hedge ratio {snap['hedge_ratio'] * 100:.1f}%")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hedge_delta")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("build-fx", help="build data/usdjpy_daily.parquet from HistData zips")
    a.add_argument("--histdata-dir", required=True)
    a.set_defaults(fn=cmd_build_fx)
    r = sub.add_parser("run", help="run the study and write outputs/")
    r.add_argument("--placeholder-rates", action="store_true", help="synthetic flat rates, outputs labelled")
    r.add_argument("--n-boot", type=int, default=10_000)
    r.set_defaults(fn=cmd_run)
    t = sub.add_parser("today", help="hedge ratio and Greeks for a spot level")
    t.add_argument("--spot", type=float, required=True)
    t.add_argument("--r-usd", type=float)
    t.add_argument("--r-jpy", type=float)
    t.add_argument("--basis", type=float, default=0.0030)
    t.add_argument("--sigma", type=float)
    t.add_argument("--strike", type=float)
    t.add_argument("--tau", type=float, default=1.0)
    t.add_argument("--kappa", type=float)
    t.add_argument("--date")
    t.set_defaults(fn=cmd_today)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
