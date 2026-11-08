"""The five exhibits. Drawing only: palette, page frame and number formats live in style.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator

from . import gk, style
from .style import AMBER, GRID, INK, NAVY, SHADE, STEEL, TEXT_2, Page

TEST_START = pd.Timestamp("2016-01-01")


def _pct(v, _=None) -> str:
    return f"{v:.0f}%".replace("-", "−")


def _pp(v, _=None) -> str:
    return f"{v:.1f}".replace("-", "−")


def _episodes(out: dict) -> list[tuple[str, str, pd.Timestamp, pd.Timestamp]]:
    eps = out["episodes"]
    return [(style.letters(len(eps))[i], r["episode"], pd.Timestamp(r["from"]), pd.Timestamp(r["to"]))
            for i, r in eps.iterrows()]


def _key_note(out: dict) -> str:
    return "  ".join(f"{L} {name}" for L, name, _, _ in _episodes(out)) + "."


def _year_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


# ---------------------------------------------------------------------------------------
def exhibit1(out: dict, path: Path, placeholder: bool) -> Path:
    f = out["frames"]["SP"]
    f = f.loc["2006-01-01":]
    pg = Page("Exhibit 1: Hedge ratio follows the put delta as USD/JPY falls",
              "USD/JPY, yen per dollar (top); SP hedge ratio, % of USD assets (bottom)",
              note="Shaded: " + _key_note(out) + " Line marks the start of the test period.",
              synthetic=placeholder)
    l, b, w, h = pg.rect(top=0.12, bottom=0.30)
    gap = 0.07 * h
    h_bot = 0.34 * h
    h_top = h - h_bot - gap
    top = pg.fig.add_axes([l, b + h_bot + gap, w, h_top])
    bot = pg.fig.add_axes([l, b, w, h_bot], sharex=top)
    top.plot(f.index, f["spot"], color=INK, lw=1.0, zorder=4)
    bot.fill_between(f.index, f["h"] * 100, 0, color=NAVY, alpha=0.9, lw=0, step="post", zorder=4)
    bot.plot(f.index, f["h"] * 100, color=NAVY, lw=0.6, drawstyle="steps-post", zorder=5)
    for L, _, a, z in _episodes(out):
        z = max(z, a + pd.Timedelta(days=12))
        for ax in (top, bot):
            ax.axvspan(a, z, color=SHADE, zorder=0, lw=0)
        top.axvspan(a, z, ymin=0, ymax=1, facecolor="none", edgecolor=AMBER, lw=0.4, zorder=3)
        bot.axvspan(a, z, facecolor="none", edgecolor=AMBER, lw=0.4, zorder=3)
        top.text(a + (z - a) / 2, 1.0, L, transform=top.get_xaxis_transform(), color=AMBER, fontsize=8,
                 fontweight="bold", ha="center", va="bottom")
    for ax in (top, bot):
        ax.axvline(TEST_START, color=INK, lw=0.6, zorder=2)
    top.text(TEST_START - pd.Timedelta(days=60), 0.04, "Design", transform=top.get_xaxis_transform(),
             fontsize=7, color=TEXT_2, ha="right", va="bottom")
    top.text(TEST_START + pd.Timedelta(days=60), 0.04, "Test", transform=top.get_xaxis_transform(),
             fontsize=7, color=TEXT_2, ha="left", va="bottom")
    top.set_ylim(60, 170)
    top.set_yticks([80, 100, 120, 140, 160])
    bot.set_ylim(0, 100)
    bot.yaxis.set_major_locator(MultipleLocator(25))
    bot.yaxis.set_major_formatter(FuncFormatter(_pct))
    top.tick_params(labelbottom=False, bottom=False)
    _year_axis(bot)
    bot.set_xlim(pd.Timestamp("2006-01-01"), pd.Timestamp("2026-12-31"))
    return pg.finish(path)


# ---------------------------------------------------------------------------------------
def exhibit2(out: dict, path: Path, placeholder: bool) -> Path:
    t = out["table"]
    t = t[t["period"] == "test"].set_index("strategy")
    pg = Page("Exhibit 2: Tail risk against return, test period",
              "Annual return (x) and monthly CVaR 5% (y), % in JPY, 2016 to 2026",
              note="Higher on the chart is a shallower tail. SP variants are the pre-declared ablations.",
              synthetic=placeholder)
    ax = pg.axes(left=0.30, right=0.52, top=0.12, bottom=0.34)
    ax.grid(True, axis="both")
    main = {"SP": NAVY, "H-matched": INK, "Trend": INK}
    var = ("SP-ATM", "SP-trail", "SP-jump")
    pts = {n: (t.loc[n, "ann_return"] * 100, t.loc[n, "cvar5_month"] * 100) for n in t.index}
    # label offsets in points: (dx, dy, ha)
    off = {"SP": (6, 4, "left"), "H-matched": (6, -9, "left"), "Trend": (6, 3, "left"), "H0": (6, 3, "left"),
           "H50": (6, 3, "left"), "H100": (6, 3, "left"), "Cheap-hedge": (6, 3, "left"),
           "SP-ATM": (-6, -9, "right"), "SP-trail": (-6, 3, "right"), "SP-jump": (6, -9, "left")}
    merged = {}
    for n, (x, y) in pts.items():
        twin = next((m for m, (mx, my) in pts.items() if m != n and m in merged and abs(mx - x) < 0.05
                     and abs(my - y) < 0.05), None)
        if twin:
            merged[twin].append(n)
        else:
            merged[n] = [n]
    for n, (x, y) in pts.items():
        if n not in merged:
            continue
        label = ", ".join(merged[n])
        if n == "SP":
            c, s, mk = NAVY, 38, "o"
        elif n in var:
            c, s, mk = NAVY, 16, "D"
        elif n in ("H-matched", "Trend"):
            c, s, mk = INK, 26, "s"
        else:
            c, s, mk = STEEL, 22, "s"
        ax.scatter([x], [y], s=s, color=c, marker=mk, zorder=8 if n == "SP" else 5, lw=0)
        dx, dy, ha = off.get(n, (6, 3, "left"))
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.5,
                    color=NAVY if n.startswith("SP") else TEXT_2,
                    fontweight="bold" if n in ("SP", "H-matched", "Trend") else "normal", zorder=6)
    xs = [p[0] for p in pts.values()]
    ys = [p[1] for p in pts.values()]
    ax.set_xlim(min(xs) - 0.9, max(xs) + 1.6)
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
    ax.xaxis.set_major_formatter(FuncFormatter(_pct))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%".replace("-", "−")))
    return pg.finish(path)


# ---------------------------------------------------------------------------------------
def exhibit3(out: dict, path: Path, placeholder: bool) -> Path:
    eps = out["episodes"]
    series = [("SP", NAVY), ("H-matched", INK), ("H0", STEEL), ("H100", "#C9CED3")]
    n = len(eps)
    pg = Page("Exhibit 3: Episode returns, SP against fixed hedges",
              "JPY return over each episode, %", note="Episode dates are pre-registered. "
              "H0 unhedged, H100 fully hedged.", synthetic=placeholder)
    ax = pg.axes(left=1.55, right=0.22, top=0.30, bottom=0.30)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    bw = 0.19
    for j, (name, col) in enumerate(series):
        pos = np.arange(n) + (j - 1.5) * bw
        ax.barh(pos, eps[name] * 100, height=bw * 0.9, color=col, lw=0, zorder=4)
    ax.axvline(0, color=INK, lw=0.8, zorder=5)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{L}  {e}" for L, e in zip(style.letters(n), eps["episode"])], fontsize=8)
    ax.tick_params(axis="y", labelleft=True, labelright=False)
    ax.invert_yaxis()
    ax.set_ylim(n - 0.5, -0.5)
    ax.xaxis.set_major_formatter(FuncFormatter(_pct))
    lo, hi = float(eps[[s for s, _ in series]].min().min() * 100), float(eps[[s for s, _ in series]].max().max() * 100)
    ax.set_xlim(min(lo - 1, -1), hi + 1)
    style.legend_above(ax, [style.sq_marker(c) for _, c in series], [s for s, _ in series])
    return pg.finish(path)


# ---------------------------------------------------------------------------------------
def exhibit4(out: dict, path: Path, placeholder: bool) -> Path:
    g = out["greeks"]
    mk = out["market"]
    last = g.iloc[-1]
    K = float(last["strike"])
    sigma = float(g["sigma"].loc["2016-01-01":].median())
    ru, rj = float(mk.r_usd.iloc[-1]), float(mk.r_jpy.iloc[-1]) + 0.0
    basis = mk.basis
    spot_now = float(mk.close.iloc[-1])
    tau_now = float(last["tau"])
    S = np.linspace(K * 0.80, K * 1.25, 300)
    pg = Page("Exhibit 4: Hedge ratio and gamma as a function of spot",
              "Hedge ratio, % of USD assets (top); gamma, hedge ratio change per one yen, pp (bottom)",
              note=f"Quarter with strike {K:.1f} and volatility {sigma * 100:.1f}%. "
                   "Lines show tenor at reset (1.00y) and at quarter end (0.75y).",
              synthetic=placeholder)
    l, b, w, h = pg.rect(top=0.12, bottom=0.30)
    gap = 0.08 * h
    h_bot = 0.32 * h
    top = pg.fig.add_axes([l, b + h_bot + gap, w, h - h_bot - gap])
    bot = pg.fig.add_axes([l, b, w, h_bot], sharex=top)
    for tau, col, ls in ((1.0, NAVY, "-"), (0.75, STEEL, "-")):
        d = -gk.put_forward_delta(S, K, tau, sigma, rj, ru + basis) * 100
        gm = gk.gamma(S, K, tau, sigma, rj, ru + basis) * 100  # pp of notional per yen
        top.plot(S, d, color=col, lw=1.5 if col == NAVY else 1.1, ls=ls)
        bot.plot(S, gm, color=col, lw=1.5 if col == NAVY else 1.1, ls=ls)
    for ax in (top, bot):
        ax.axvline(K, color=AMBER, lw=0.8, ls=(0, (3, 2)), zorder=2)
        ax.axvline(spot_now, color=INK, lw=0.6, zorder=2)
    d_now = -gk.put_forward_delta(spot_now, K, tau_now, sigma, rj, ru + basis) * 100
    g_now = gk.gamma(spot_now, K, tau_now, sigma, rj, ru + basis) * 100
    top.scatter([spot_now], [d_now], s=22, color=INK, zorder=6, lw=0)
    bot.scatter([spot_now], [g_now], s=22, color=INK, zorder=6, lw=0)
    top.text(K, 0.97, "Strike ", transform=top.get_xaxis_transform(), color=AMBER, fontsize=7.5,
             va="top", ha="right")
    top.text(spot_now, 0.97, " Spot", transform=top.get_xaxis_transform(), color=INK, fontsize=7.5,
             va="top", ha="left")
    top.set_ylim(0, 100)
    top.yaxis.set_major_locator(MultipleLocator(25))
    top.yaxis.set_major_formatter(FuncFormatter(_pct))
    bot.set_ylim(0, None)
    bot.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    top.tick_params(labelbottom=False, bottom=False)
    bot.set_xlim(S[0], S[-1])
    bot.xaxis.set_major_locator(MultipleLocator(10))
    return pg.finish(path)


# ---------------------------------------------------------------------------------------
def exhibit5(out: dict, path: Path, placeholder: bool) -> Path:
    p = out["primary"]
    rows = [("Primary endpoint", p["d_cvar"], *p["d_cvar_ci"])]
    for _, r in out["robust"].iterrows():
        rows.append((r["check"], r["d_cvar"], *r["d_cvar_ci"]))
    pg = Page("Exhibit 5: Tail difference, SP minus H-matched, across checks",
              "Change in monthly CVaR 5% tail loss, percentage points, with 95% bootstrap interval",
              note="Left of zero means SP loses less in its worst months. Test period. Interval from "
                   "a 21-day block bootstrap.", synthetic=placeholder)
    ax = pg.axes(left=1.35, right=0.22, top=0.12, bottom=0.30)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    n = len(rows)
    for i, (name, v, lo, hi) in enumerate(rows):
        col = NAVY if i == 0 else STEEL
        ax.plot([lo * 100, hi * 100], [i, i], color=col, lw=1.6, solid_capstyle="butt", zorder=4)
        ax.scatter([v * 100], [i], s=26, color=col, marker="s" if i else "D", zorder=5, lw=0)
    ax.axvline(0, color=INK, lw=0.8, zorder=3)
    ax.axhline(0.5, color=GRID, lw=0.6, zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.tick_params(axis="y", labelleft=True, labelright=False)
    ax.set_ylim(n - 0.5, -0.5)
    lo = min(r[2] for r in rows) * 100
    hi = max(r[3] for r in rows) * 100
    pad = (hi - lo) * 0.06
    ax.set_xlim(lo - pad, hi + pad)
    ax.xaxis.set_major_formatter(FuncFormatter(_pp))
    return pg.finish(path)


def make_all(out: dict, out_dir: Path, placeholder: bool) -> list[Path]:
    d = Path(out_dir) / "charts"
    d.mkdir(parents=True, exist_ok=True)
    fns = [("exhibit1_hedge_ratio.png", exhibit1), ("exhibit2_tail_vs_carry.png", exhibit2),
           ("exhibit3_episodes.png", exhibit3), ("exhibit4_delta_profile.png", exhibit4),
           ("exhibit5_robustness.png", exhibit5)]
    paths = [fn(out, d / name, placeholder) for name, fn in fns]
    plt.close("all")
    return paths
