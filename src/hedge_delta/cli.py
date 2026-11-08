"""python -m hedge_delta <build-fx | run | render | extras | today>"""
from __future__ import annotations

import argparse
import json
import pickle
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


def _is_root(path: Path) -> bool:
    return path.resolve() == OUT.resolve()


def cmd_run(args) -> int:
    placeholder = args.placeholder_rates
    out_dir = Path(args.out) if args.out else (OUT / "placeholder" if placeholder else OUT)
    if placeholder and _is_root(out_dir):
        print(f"Refusing to write placeholder results into {OUT}/. Use a different --out "
              f"(default is {OUT / 'placeholder'}).", file=sys.stderr)
        return 2
    pkl = out_dir / "run.pkl"
    if pkl.exists() and not args.force:
        print(f"{pkl} already exists. The pre-registered run is done once; use `render` to redraw, "
              "or --out for a different directory.", file=sys.stderr)
        return 2
    from . import charts, report, study
    daily = pd.read_parquet(FX)
    r_usd, r_jpy = _rates(daily, placeholder)
    out = study.run_all(daily, r_usd, r_jpy, n_boot=args.n_boot)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(pkl, "wb") as fh:
        pickle.dump(out, fh)
    charts.make_all(out, out_dir, placeholder)
    md = report.write(out, out_dir, placeholder)
    print(f"Wrote {md}")
    print(report.headline(out))
    return 0


def cmd_render(args) -> int:
    run = Path(args.run) if args.run else OUT / "run.pkl"
    if not run.exists():
        print(f"{run} not found. Nothing to render.", file=sys.stderr)
        return 2
    placeholder = args.placeholder or "placeholder" in run.resolve().parts
    out_dir = Path(args.out) if args.out else run.parent
    if placeholder and _is_root(out_dir):
        print(f"Refusing to write placeholder results into {OUT}/.", file=sys.stderr)
        return 2
    from . import charts, report
    with open(run, "rb") as fh:
        out = pickle.load(fh)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = charts.make_all(out, out_dir, placeholder)
    x = None if placeholder else _load_extras(run)
    if x is not None:
        paths += charts.make_extras(out, x, out_dir, placeholder)
    md = report.write(out, out_dir, placeholder, x)
    print(f"Wrote {md} and {len(paths)} charts in {out_dir / 'charts'}")
    print(report.headline(out))
    return 0


def _load_extras(run_path: Path):
    path = run_path.parent / "extras.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        return pickle.load(fh)


def cmd_extras(args) -> int:
    """Run the addendum items once (prereg-v1.1/1.2) from outputs/run.pkl into outputs/extras.pkl."""
    from . import charts, extras, rates, report
    run = OUT / "run.pkl"
    if not run.exists():
        print(f"{run} not found. Run the study first.", file=sys.stderr)
        return 2
    target = OUT / "extras.pkl"
    if target.exists() and not args.force:
        print(f"{target} already exists. Use `render` to redraw, or --force to re-run.", file=sys.stderr)
        return 2
    before = extras.sha256(run)
    with open(run, "rb") as fh:
        out = pickle.load(fh)
    x = extras.run_extras(out, rates.fetch(rates.UST_10Y, FRED), n_boot=args.n_boot)
    x["meta"] = {"run_sha256": before, "prereg_tag": "prereg-v1.2", "n_boot": args.n_boot, "seed": 7}
    if extras.sha256(run) != before:
        print("run.pkl changed while running extras. Stopping.", file=sys.stderr)
        return 3
    with open(target, "wb") as fh:
        pickle.dump(x, fh)
    charts.make_extras(out, x, OUT, False)
    report.write(out, OUT, False, x)
    print(f"Wrote {target}, {OUT / 'exploratory.md'} and the addendum section of {OUT / 'results.md'}")
    return 0


def _load_run():
    path = OUT / "run.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _results_kappa():
    """Kappa from results.json, only if that file is not from a placeholder run."""
    try:
        res = json.loads((OUT / "results.json").read_text())
    except Exception:
        return None
    if res.get("placeholder", True):
        return None
    return float(res["kappa"])


def _cost63(run, daily, usd, jpy, basis, overridden: bool):
    """63-day average hedging cost as the backtest computes it (Market.cost_average), or None."""
    try:
        if run is not None and not overridden:
            v = run["market"].cost_average(63).clip(lower=0).iloc[-1]
        elif daily is not None and usd is not None and jpy is not None:
            from .engine import Market
            v = Market(daily["close"], usd, jpy, basis=basis).cost_average(63).clip(lower=0).iloc[-1]
        else:
            return None
        return float(v) if np.isfinite(v) else None
    except Exception:
        return None


def cmd_today(args) -> int:
    from . import study, today
    run = _load_run()
    fb: list[str] = []
    daily = pd.read_parquet(FX) if FX.exists() else None
    if args.live and run is None:
        print(f"--live needs {OUT / 'run.pkl'}.", file=sys.stderr)
        return 2
    g = run["greeks"].iloc[-1] if (args.live and run is not None) else None

    # spot
    spot = args.spot
    if spot is None:
        if run is not None:
            spot = float(run["market"].close.iloc[-1])
        elif daily is not None:
            spot = float(daily["close"].dropna().iloc[-1])
        else:
            print("No --spot given and no price data found.", file=sys.stderr)
            return 2
    ref_date = (run["market"].close.index[-1] if run is not None else
                (daily["close"].dropna().index[-1] if daily is not None else None))

    # rates from the FRED cache
    usd = jpy = None
    if FRED.exists() and (args.r_usd is None or args.r_jpy is None or run is None):
        try:
            from . import rates
            usd, jpy = rates.usd_rate(FRED), rates.jpy_rate(FRED)
        except Exception:
            pass

    def cached(series, name):
        if series is None:
            fb.append(name)
            return None
        s = series.dropna()
        if args.live and ref_date is not None:
            return float(rates.on_days(s, pd.DatetimeIndex([ref_date])).iloc[0])
        return float(s.iloc[-1])

    r_usd = args.r_usd if args.r_usd is not None else cached(usd, "r_usd")
    r_jpy = args.r_jpy if args.r_jpy is not None else cached(jpy, "r_jpy")
    if r_usd is None:
        r_usd = 0.035
    if r_jpy is None:
        r_jpy = 0.0
    for name in fb:
        print(f"Warning: no {name} given or cached, using a default", file=sys.stderr)

    # basis, sigma, strike, tenor, kappa
    if args.basis is not None:
        basis = args.basis
    elif run is not None:
        basis = float(run["market"].basis)
    else:
        basis = 0.0030
        fb.append("basis")
    if args.sigma is not None:
        sigma = args.sigma
    elif g is not None:
        sigma = float(g["sigma"])
    elif run is not None:
        sigma = float(run["vols"]["har"].dropna().iloc[-1])
    elif daily is not None and "rv" in daily:
        sigma = float(study.vol_inputs(daily)["har"].dropna().iloc[-1])
    else:
        sigma = 0.10
        fb.append("sigma")
    strike = args.strike if args.strike is not None else (float(g["strike"]) if g is not None else None)
    tau = args.tau if args.tau is not None else (float(g["tau"]) if g is not None else 1.0)
    if args.kappa is not None:
        kappa = args.kappa
    elif run is not None:
        kappa = float(run["kappa"])
    elif _results_kappa() is not None:
        kappa = _results_kappa()
    else:
        kappa = 0.02
        fb.append("kappa")
        print("Warning: no kappa from a real run, using a default of 0.02", file=sys.stderr)

    overridden = args.r_usd is not None or args.r_jpy is not None or args.basis is not None
    cost63 = _cost63(run, daily, usd, jpy, basis, overridden)
    date = str(ref_date.date()) if (args.live and ref_date is not None) else args.date
    placeholder = bool({"r_usd", "r_jpy"} & set(fb))
    out_dir = Path(args.out) if args.out else (OUT / "placeholder" if placeholder else OUT)
    if placeholder and _is_root(out_dir):
        print(f"Refusing to write a page built on default rates into {OUT}/.", file=sys.stderr)
        return 2
    snap = today.snapshot(spot, r_usd, r_jpy, basis, sigma, strike, tau, kappa, cost63, date=date,
                          placeholder=placeholder, fallbacks=fb, live=args.live)
    path = today.render_html(snap, out_dir / "today.html")
    print(f"Wrote {path}: hedge ratio {snap['hedge_ratio'] * 100:.1f}%")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hedge_delta")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("build-fx", help="build data/usdjpy_daily.parquet from HistData zips")
    a.add_argument("--histdata-dir", required=True)
    a.set_defaults(fn=cmd_build_fx)
    r = sub.add_parser("run", help="run the study once and write outputs/")
    r.add_argument("--placeholder-rates", action="store_true",
                   help="synthetic flat rates; writes to outputs/placeholder, never outputs/")
    r.add_argument("--n-boot", type=int, default=10_000)
    r.add_argument("--out", help="output directory (default outputs, or outputs/placeholder)")
    r.add_argument("--force", action="store_true", help="overwrite an existing run.pkl")
    r.set_defaults(fn=cmd_run)
    d = sub.add_parser("render", help="redraw charts and report from outputs/run.pkl without re-running")
    d.add_argument("--run", help="pickle to load (default outputs/run.pkl)")
    d.add_argument("--out", help="output directory (default: the pickle's directory)")
    d.add_argument("--placeholder", action="store_true", help="label as synthetic (implied for outputs/placeholder)")
    d.set_defaults(fn=cmd_render)
    x = sub.add_parser("extras", help="run the pre-registration addendum items once into outputs/extras.pkl")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--force", action="store_true")
    x.set_defaults(fn=cmd_extras)
    t = sub.add_parser("today", help="hedge ratio and Greeks for a spot level")
    t.add_argument("--spot", type=float, help="default: last close in the data")
    t.add_argument("--r-usd", type=float)
    t.add_argument("--r-jpy", type=float)
    t.add_argument("--basis", type=float, help="default: 0.0030 (or the run's basis)")
    t.add_argument("--sigma", type=float)
    t.add_argument("--strike", type=float)
    t.add_argument("--tau", type=float)
    t.add_argument("--kappa", type=float)
    t.add_argument("--date")
    t.add_argument("--live", action="store_true",
                   help="take strike, tenor and volatility from the last row of the backtest")
    t.add_argument("--out", help="output directory (default outputs)")
    t.set_defaults(fn=cmd_today)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
