"""The seven exhibits. Drawing only: palette, page frame and number formats live in style.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

from . import gk, style
from . import metrics as mt
from .style import AMBER, GRID, INK, NAVY, SHADE, STEEL, TEXT_2, Page
from .today import forward_gamma

TEST_START = pd.Timestamp("2016-01-01")
TEST_END = ("2016-01-01", "2026-10-30")
LIGHT = "#C9CED3"
BIN_EDGES = [0, 0.06, 0.18, 0.34, 0.5, 0.66, 0.82, 0.94, 1.0]
TICK = 11


def _signed(v: float, d: int = 1, suffix: str = "") -> str:
    text = f"{abs(v):.{d}f}"
    if float(text) == 0:
        return text + suffix
    return ("+" if v > 0 else "−") + text + suffix


def _fmt(d: int = 0, suffix: str = "", signed: bool = False):
    def f(v, _=None) -> str:
        if signed:
            return _signed(v, d, suffix)
        text = f"{v:.{d}f}{suffix}"
        return text.replace("-", "−") if float(f"{v:.{d}f}") != 0 else f"{0:.{d}f}{suffix}"
    return FuncFormatter(f)


def _episodes(out: dict) -> list[tuple[str, str, pd.Timestamp, pd.Timestamp]]:
    eps = out["episodes"]
    letters = style.letters(len(eps))
    return [(letters[k], r["episode"], pd.Timestamp(r["from"]), pd.Timestamp(r["to"]))
            for k, (_, r) in enumerate(eps.iterrows())]


def _key_note(out: dict, lo: pd.Timestamp | None = None) -> str:
    return "  ".join(f"{L} {name}" for L, name, _, z in _episodes(out) if lo is None or z >= lo) + "."


def _year_axis(ax, step: int = 2) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator(step))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _shade(axes, top_ax, out: dict, lo: pd.Timestamp, hi: pd.Timestamp, min_days: int = 28) -> None:
    """Episode bands on every axes, with the letter above the top axes. Only episodes inside [lo, hi]."""
    for L, _, a, z in _episodes(out):
        if z < lo or a > hi:
            continue
        a, z = max(a, lo), min(max(z, a + pd.Timedelta(days=min_days)), hi)
        for ax in axes:
            ax.axvspan(a, z, color=SHADE, zorder=0, lw=0)
        top_ax.text(a + (z - a) / 2, 1.015, L, transform=top_ax.get_xaxis_transform(), color=AMBER, fontsize=11,
                    fontweight="bold", ha="center", va="bottom")


def _stack(pg: Page, top_share: float = 0.66, gap_in: float = 0.14, **kw):
    l, b, w, h = pg.rect(**kw)
    gap = pg.fy(gap_in)
    h_bot = (h - gap) * (1 - top_share)
    h_top = h - gap - h_bot
    top = pg.fig.add_axes([l, b + h_bot + gap, w, h_top])
    bot = pg.fig.add_axes([l, b, w, h_bot], sharex=top)
    return top, bot


def _maxdd(w: pd.Series) -> float:
    return float((w / w.cummax() - 1).min() * 100)


def _test_wealth(frame: pd.DataFrame) -> pd.Series:
    return mt.window(frame, *TEST_END[:1])["wealth_jpy"]


# ---------------------------------------------------------------------------------------
def exhibit1(out: dict, path: Path, placeholder: bool) -> Path:
    """Wealth indexed to 100 and underwater drawdown, test period."""
    spec = [("SP", NAVY, 1.7, "-", 5), ("H-matched", STEEL, 1.3, "-", 4), ("H0", INK, 1.0, "-", 3),
            ("H100", STEEL, 1.5, (0, (4, 2)), 2)]
    w = {n: _test_wealth(out["frames"][n]) for n, *_ in spec}
    pg = Page("Exhibit 1: Yen wealth and drawdown, 2016 to 2026",
              "JPY wealth, indexed to 100 at 1 Jan 2016 (top); decline from previous peak, % (bottom)",
              note="Shaded: " + _key_note(out, TEST_START) + " H-matched holds SP's average hedge ratio. Maximum drawdown: " + ", ".join(f"{n} {_signed(_maxdd(w[n]), 1, '%')}" for n, *_ in spec) + ".",
              synthetic=placeholder)
    top, bot = _stack(pg, top_share=0.64, top=0.34, bottom=0.34)
    lo, hi = w["SP"].index[0], w["SP"].index[-1]
    for n, col, lw, ls, z in spec:
        idx = w[n] / w[n].iloc[0] * 100
        top.plot(idx.index, idx, color=col, lw=lw, ls=ls, zorder=z)
        if n in ("SP", "H-matched", "H0"):
            dd = (w[n] / w[n].cummax() - 1) * 100
            bot.plot(dd.index, dd, color=col, lw=lw, zorder=z)
            if n == "SP":
                bot.fill_between(dd.index, dd, 0, color=NAVY, alpha=0.12, lw=0, zorder=1)
    _shade([top, bot], top, out, lo, hi)
    top.legend([style.line_key(c, ls, lw) for _, c, lw, ls, _ in spec], ["SP", "H-matched", "H0 (unhedged)", "H100 (fully hedged)"],
               loc="upper left", bbox_to_anchor=(0.005, 0.99), ncol=1, handlelength=2.0, labelspacing=0.35)
    top.set_ylim(80, 178)
    top.set_yticks([100, 120, 140, 160])
    bot.set_ylim(-21, 0)
    bot.set_yticks([-20, -15, -10, -5, 0])
    bot.yaxis.set_major_formatter(_fmt(0, "%"))
    top.tick_params(labelbottom=False, bottom=False)
    _year_axis(bot)
    bot.set_xlim(lo, hi + pd.Timedelta(days=40))
    return pg.finish(path)


# ---------------------------------------------------------------------------------------
def exhibit2(out: dict, path: Path, placeholder: bool) -> Path:
    f = out["frames"]["SP"].loc["2006-01-01":]
    pg = Page("Exhibit 2: USD/JPY and the SP hedge ratio, 2006 to 2026",
              "USD/JPY, yen per dollar (top); SP hedge ratio, % of USD assets (bottom)",
              note="Shaded: " + _key_note(out) + " Line marks the start of the test period.",
              synthetic=placeholder)
    top, bot = _stack(pg, top_share=0.62, top=0.32, bottom=0.34)
    top.plot(f.index, f["spot"], color=INK, lw=1.2, zorder=4)
    bot.fill_between(f.index, f["h"] * 100, 0, color=NAVY, lw=0, step="post", zorder=4)
    lo, hi = pd.Timestamp("2006-01-01"), pd.Timestamp("2026-12-31")
    _shade([top, bot], top, out, lo, hi, min_days=24)
    for ax in (top, bot):
        ax.axvline(TEST_START, color=INK, lw=0.8, zorder=2)
    top.text(TEST_START - pd.Timedelta(days=70), 0.04, "Design", transform=top.get_xaxis_transform(),
             fontsize=10.5, color=TEXT_2, ha="right", va="bottom")
    top.text(TEST_START + pd.Timedelta(days=70), 0.04, "Test", transform=top.get_xaxis_transform(),
             fontsize=10.5, color=TEXT_2, ha="left", va="bottom")
    top.set_ylim(60, 170)
    top.set_yticks([80, 100, 120, 140, 160])
    bot.set_ylim(0, 100)
    bot.yaxis.set_major_locator(MultipleLocator(25))
    bot.yaxis.set_major_formatter(_fmt(0, "%"))
    top.tick_params(labelbottom=False, bottom=False)
    _year_axis(bot)
    bot.set_xlim(lo, hi)
    return pg.finish(path)


# ---------------------------------------------------------------------------------------
def _blocks(frame: pd.DataFrame, step: int = 21) -> pd.DataFrame:
    """Non-overlapping 21-day periods in the test window: JPY wealth return and USD/JPY change, in %."""
    f = mt.window(frame, *TEST_END[:1]).iloc[::step]
    return pd.DataFrame({"ret": f["wealth_jpy"].pct_change() * 100, "dS": f["spot"].pct_change() * 100}).dropna()


def exhibit3(out: dict, path: Path, placeholder: bool) -> Path:
    """Investor's 21-day return against the 21-day USD/JPY change, binned means."""
    spec = [("SP", NAVY, 2.4, 1), ("H-matched", STEEL, 1.7, 2), ("H0", INK, 1.2, 3)]
    blk = {n: _blocks(out["frames"][n]) for n, *_ in spec}
    base = blk["SP"]
    pg = Page("Exhibit 3: 21-day yen return against USD/JPY change, test period",
              "Investor return, % (vertical) against USD/JPY change, % (horizontal), non-overlapping periods",
              note=f"{len(base)} periods. Points are SP periods. Lines join mean returns in eight bins of USD/JPY "
                   "change; the outer bins hold the 6% most extreme periods.", synthetic=placeholder)
    ax = pg.axes(top=0.30, bottom=0.62)
    ax.grid(True, axis="both")
    ax.scatter(base["dS"], base["ret"], s=16, color=NAVY, alpha=0.22, lw=0, zorder=2)
    bins = pd.qcut(base["dS"], BIN_EDGES, labels=False)
    xm = base["dS"].groupby(bins).mean()
    for n, col, lw, z in spec:
        ym = blk[n]["ret"].groupby(bins).mean()
        ax.plot(xm, ym, color=col, lw=lw, marker="s", ms=5.5, zorder=z + 4, mec=col)
    ax.axhline(0, color=INK, lw=0.8, zorder=3)
    ax.axvline(0, color=INK, lw=0.8, zorder=3)
    style.legend_above(ax, [plt.Line2D([], [], color=c, lw=lw, marker="s", ms=5.5) for _, c, lw, _ in spec],
                       [n for n, *_ in spec])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=9))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax.xaxis.set_major_formatter(_fmt(0, "%"))
    ax.yaxis.set_major_formatter(_fmt(0, "%"))
    ax.set_xlabel("USD/JPY change over 21 trading days", fontsize=11, color=TEXT_2, labelpad=6)
    return pg.finish(path)


# ---------------------------------------------------------------------------------------
def exhibit4(out: dict, path: Path, placeholder: bool) -> Path:
    """Episode returns, horizontal bars with value labels."""
    eps = out["episodes"]
    series = [("SP", NAVY), ("H-matched", STEEL), ("H0", INK)]
    n = len(eps)
    h100 = eps["H100"] * 100
    pg = Page("Exhibit 4: Returns in the six pre-registered episodes",
              "JPY return from the last close before each episode to its end, %",
              note=f"H100 (fully hedged) returned {_signed(h100.min(), 1, '%')} to {_signed(h100.max(), 1, '%')} "
                   "in every episode and is not drawn.",
              synthetic=placeholder)
    ax = pg.axes(left=2.15, right=0.30, top=0.14, bottom=0.34)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    bw = 0.29
    vals = eps[[s for s, _ in series]] * 100
    lo, hi = float(vals.min().min()), float(vals.max().max())
    for j, (name, col) in enumerate(series):
        pos = np.arange(n) + (j - 1) * bw
        ax.barh(pos, vals[name], height=bw * 0.94, color=col, lw=0, zorder=4)
        for p, v in zip(pos, vals[name]):
            ax.annotate(_signed(v, 1, "%") if round(v, 1) != 0 else "0.0%", (v, p), xytext=(4 if v >= 0 else -4, 0),
                        textcoords="offset points", ha="left" if v >= 0 else "right", va="center",
                        fontsize=9, color=INK if name != "H-matched" else TEXT_2, zorder=6)
    ax.axvline(0, color=INK, lw=0.9, zorder=5)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{L}  {e}" for L, e in zip(style.letters(n), eps["episode"])], fontsize=11)
    ax.tick_params(axis="y", labelleft=True, labelright=False, labelcolor=INK)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(lo - 5.0, hi + 3.2)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_formatter(_fmt(0, "%"))
    ax.legend([style.sq_marker(c) for _, c in series], [s for s, _ in series], loc="lower left",
              bbox_to_anchor=(0.0, 0.0), ncol=1, labelspacing=0.4, handletextpad=0.4)
    return pg.finish(path)


# ---------------------------------------------------------------------------------------
def exhibit5(out: dict, path: Path, placeholder: bool) -> Path:
    """Hedge ratio and forward gamma against spot, for the quarter's strike and last volatility."""
    g, mk = out["greeks"], out["market"]
    last = g.iloc[-1]
    K, sigma, tau_now = float(last["strike"]), float(last["sigma"]), float(last["tau"])
    rj, rf = float(mk.r_jpy.iloc[-1]), float(mk.r_usd.iloc[-1]) + float(mk.basis)
    spot_now = float(mk.close.iloc[-1])
    S = np.linspace(K * 0.84, K * 1.16, 400)
    pg = Page("Exhibit 5: Hedge ratio and gamma as a function of spot",
              "Hedge ratio, % of USD assets (top); forward gamma, pp of hedge ratio per 1 yen (bottom)",
              note=f"Strike {K:.1f}, volatility {sigma * 100:.1f}%, rates at {mk.close.index[-1]:%d %b %Y}. "
                   "Hedge ratio is the put's forward delta; gamma is its slope.",
              synthetic=placeholder)
    top, bot = _stack(pg, top_share=0.62, top=0.18, bottom=0.34)
    curves = [(1.0, NAVY, 2.4, "Tenor 1.00y, at reset"), (0.75, STEEL, 1.8, "Tenor 0.75y, quarter end")]
    for tau, col, lw, label in curves:
        h = -gk.put_forward_delta(S, K, tau, sigma, rj, rf) * 100
        gm = forward_gamma(S, K, tau, sigma, rj, rf) * 100
        top.plot(S, h, color=col, lw=lw, zorder=4)
        bot.plot(S, gm, color=col, lw=lw, zorder=4)
    # direct labels with thin leaders, placed where the two curves are furthest apart
    spots = {1.0: (K * 1.10, (K * 1.10, 50), "center", NAVY), 0.75: (K * 1.115, (K * 1.085, 6), "right", TEXT_2)}
    for tau, col, lw, label in curves:
        xl, (tx, ty), ha, tc = spots[tau]
        yl = -gk.put_forward_delta(xl, K, tau, sigma, rj, rf) * 100
        top.annotate(label, (xl, yl), xytext=(tx, ty), textcoords="data", ha=ha, va="center", fontsize=11,
                     color=tc, zorder=7, arrowprops=dict(arrowstyle="-", color=tc, lw=0.8, shrinkA=3, shrinkB=2))
    for ax in (top, bot):
        ax.axvline(K, color=AMBER, lw=1.0, ls=(0, (4, 2.5)), zorder=2)
    top.text(K + 0.6, 0.97, "Strike", transform=top.get_xaxis_transform(), color=AMBER, fontsize=11,
             ha="left", va="top")
    d_now = -gk.put_forward_delta(spot_now, K, tau_now, sigma, rj, rf) * 100
    g_now = forward_gamma(spot_now, K, tau_now, sigma, rj, rf) * 100
    top.scatter([spot_now], [d_now], s=46, color=INK, zorder=8, lw=0)
    bot.scatter([spot_now], [g_now], s=46, color=INK, zorder=8, lw=0)
    top.annotate(f"Last close {spot_now:.1f}, tenor {tau_now:.2f}y: {d_now:.0f}%", (spot_now, d_now),
                 xytext=(K - 1.2, 30), textcoords="data", ha="right", va="center", fontsize=11, color=INK,
                 zorder=8, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, shrinkA=3, shrinkB=4))
    top.set_ylim(0, 100)
    top.yaxis.set_major_locator(MultipleLocator(25))
    top.yaxis.set_major_formatter(_fmt(0, "%"))
    bot.set_ylim(0, None)
    bot.yaxis.set_major_locator(MultipleLocator(1))
    bot.yaxis.set_major_formatter(_fmt(1))
    top.tick_params(labelbottom=False, bottom=False)
    bot.set_xlim(S[0], S[-1])
    bot.xaxis.set_major_locator(MultipleLocator(5))
    bot.xaxis.set_major_formatter(_fmt(0))
    return pg.finish(path)


# ---------------------------------------------------------------------------------------
def exhibit6(out: dict, path: Path, placeholder: bool) -> Path:
    """Forest plot of the primary endpoint and the robustness checks, SP minus H-matched."""
    p = out["primary"]
    rb = out["robust"]
    rb = rb[~rb["check"].isin(["costs x1", "basis 30bp"])]
    names = {"costs x2": "Costs 2x", "costs x4": "Costs 4x", "basis 0bp": "Basis 0bp", "basis 60bp": "Basis 60bp",
             "basis 100bp": "Basis 100bp", "next-close execution": "Next-close execution"}
    rows = [("Primary (costs 1x, basis 30bp)", p["d_cvar"] * 100, p["d_cvar_ci"][0] * 100, p["d_cvar_ci"][1] * 100,
             p["d_sharpe"], *p["d_sharpe_ci"])]
    for _, r in rb.iterrows():
        rows.append((names.get(r["check"], r["check"]), r["d_cvar"] * 100, r["d_cvar_ci"][0] * 100,
                     r["d_cvar_ci"][1] * 100, r["d_sharpe"], *r["d_sharpe_ci"]))
    n = len(rows)
    pg = Page("Exhibit 6: SP minus H-matched across robustness checks",
              "Point estimate and 95% bootstrap interval, test period, 2016 to 2026",
              note="Left: SP tail loss minus baseline tail loss; negative means SP loses less. "
                   "Right: Sharpe difference.", synthetic=placeholder)
    l, b, w, h = pg.rect(left=2.45, right=0.25, top=0.50, bottom=0.34)
    gap = pg.fx(0.5)
    pw = (w - gap) / 2
    a1 = pg.fig.add_axes([l, b, pw, h])
    a2 = pg.fig.add_axes([l + pw + gap, b, pw, h], sharey=a1)
    panels = [(a1, 1, "ΔCVaR5, percentage points", _fmt(1, signed=True)),
              (a2, 4, "ΔSharpe", _fmt(2, signed=True))]
    for ax, c0, title, fm in panels:
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        for i, row in enumerate(rows):
            v, lo, hi = row[c0], row[c0 + 1], row[c0 + 2]
            col = NAVY if i == 0 else STEEL
            ax.plot([lo, hi], [i, i], color=col, lw=2.6 if i == 0 else 2.0, solid_capstyle="butt", zorder=4)
            ax.scatter([v], [i], s=70 if i == 0 else 46, color=col, marker="D" if i == 0 else "s", zorder=5, lw=0)
            ax.annotate(_signed(v, 2), (v, i), xytext=(0, 9), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, color=NAVY if i == 0 else TEXT_2, zorder=6)
        ax.axvline(0, color=INK, lw=0.9, zorder=3)
        lo_ = min(r[c0 + 1] for r in rows)
        hi_ = max(r[c0 + 2] for r in rows)
        pad = (hi_ - lo_) * 0.10
        ax.set_xlim(min(lo_ - pad, -pad * 0.4), max(hi_ + pad, pad * 0.4))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_formatter(fm)
        ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=10)
        ax.set_ylim(n - 0.5, -0.5)
    a1.set_yticks(range(n))
    a1.set_yticklabels([r[0] for r in rows], fontsize=11)
    a1.tick_params(axis="y", labelleft=True, labelright=False, labelcolor=INK)
    a2.tick_params(axis="y", labelleft=False, labelright=False)
    return pg.finish(path)


# ---------------------------------------------------------------------------------------
def cost_components(frame: pd.DataFrame, window: tuple[str, str] = TEST_END) -> dict[str, float]:
    """Annualised bp of average USD asset value, JPY terms, as contributions to return."""
    f = mt.window(frame, *window)
    years = (len(f) - 1) / mt.ANN
    denom = float((f["asset_usd"] * f["spot"]).mean()) * years / 1e4
    carry = -float(f["carry_cost"].sum()) / denom
    tcost = -float(f["tcost"].sum()) / denom
    total = float(f["hedge_pnl"].sum()) / denom
    return {"Carry paid": carry, "Trading costs": tcost, "Hedge price P&L": total - carry,
            "Net of hedge": total + tcost}


def exhibit7(out: dict, path: Path, placeholder: bool) -> Path:
    """Where the hedge's cost comes from, SP against H-matched."""
    spec = [("SP", NAVY), ("H-matched", STEEL)]
    comp = {n: cost_components(out["frames"][n]) for n, _ in spec}
    groups = list(comp["SP"])
    pg = Page("Exhibit 7: Annualised hedge cost components, test period",
              "Basis points a year on average USD asset value, JPY terms; negative lowers return",
              note="Carry is the cost of the forward points. Hedge price P&L is forward P&L before carry. "
                   "Net is the sum.",
              synthetic=placeholder)
    ax = pg.axes(top=0.34, bottom=0.40)
    bw = 0.34
    allv = [v for c in comp.values() for v in c.values()]
    span = max(allv) - min(min(allv), 0)
    for j, (name, col) in enumerate(spec):
        x = np.arange(len(groups)) + (j - 0.5) * bw
        vals = [comp[name][g] for g in groups]
        ax.bar(x, vals, width=bw * 0.92, color=col, lw=0, zorder=4)
        for xi, v in zip(x, vals):
            ax.annotate(style.bp(v), (xi, v), xytext=(0, 5 if v >= 0 else -5), textcoords="offset points",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=11,
                        color=NAVY if name == "SP" else TEXT_2, fontweight="bold" if name == "SP" else "normal",
                        zorder=6)
    ax.axhline(0, color=INK, lw=0.9, zorder=5)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=11)
    ax.tick_params(axis="x", length=0, labelcolor=INK, pad=6)
    ax.set_ylim(min(min(allv), 0) - span * 0.12, max(max(allv), 0) + span * 0.04)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: style.bp(v, signed=False)))
    ax.spines["bottom"].set_visible(False)
    style.legend_above(ax, [style.sq_marker(c) for _, c in spec], [s for s, _ in spec])
    return pg.finish(path)


def make_all(out: dict, out_dir: Path, placeholder: bool) -> list[Path]:
    d = Path(out_dir) / "charts"
    d.mkdir(parents=True, exist_ok=True)
    fns = [("exhibit1_wealth_drawdown.png", exhibit1), ("exhibit2_hedge_ratio.png", exhibit2),
           ("exhibit3_convexity.png", exhibit3), ("exhibit4_episodes.png", exhibit4),
           ("exhibit5_delta_profile.png", exhibit5), ("exhibit6_robustness.png", exhibit6),
           ("exhibit7_cost_of_protection.png", exhibit7)]
    paths = [fn(out, d / name, placeholder) for name, fn in fns]
    plt.close("all")
    return paths
