"""The seven figures, plus the captions used in results.md."""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, PercentFormatter

from . import gk, style
from . import metrics as mt
from .style import AMBER, INK, NAVY, STEEL, TEXT_2
from .today import forward_gamma

TEST_START = pd.Timestamp("2016-01-01")
TEST_END = ("2016-01-01", "2026-10-30")
BIN_EDGES = [0, 0.06, 0.18, 0.34, 0.5, 0.66, 0.82, 0.94, 1.0]
LIGHT = "#C8CDD2"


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


def _years(ax, step: int = 2) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator(step))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _maxdd(w: pd.Series) -> float:
    return float((w / w.cummax() - 1).min() * 100)


def _test_wealth(frame: pd.DataFrame) -> pd.Series:
    return mt.window(frame, *TEST_END[:1])["wealth_jpy"]


# ---------------------------------------------------------------------------------------
def exhibit1(out: dict, path: Path, placeholder: bool) -> Path:
    """Wealth indexed to 100 and drawdown, test period."""
    spec = [("H0", "Unhedged", INK, 1.0, "-"), ("H100", "Fully hedged", STEEL, 1.2, (0, (4, 2))),
            ("H-matched", "H-matched (46% constant)", STEEL, 1.4, "-"), ("SP", "SP", NAVY, 1.8, "-")]
    w = {n: _test_wealth(out["frames"][n]) for n, *_ in spec}
    h_bar = out.get("h_matched")
    if h_bar is not None:
        spec[2] = ("H-matched", f"H-matched ({h_bar * 100:.0f}% constant)", STEEL, 1.4, "-")
    fig, (top, bot) = style.figure(5.6, 2, 1, sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    for n, label, col, lw, ls in spec:
        idx = w[n] / w[n].iloc[0] * 100
        top.plot(idx.index, idx, color=col, lw=lw, ls=ls, label=label)
        if n != "H100":
            dd = (w[n] / w[n].cummax() - 1) * 100
            bot.plot(dd.index, dd, color=col, lw=lw, ls=ls)
    handles, labels = top.get_legend_handles_labels()
    top.legend(handles[::-1], labels[::-1], loc="upper left", ncol=2)
    style.title(top, "JPY wealth of a USD T-bill holder under each hedge, 2016-2026")
    top.set_ylabel("Wealth (1 Jan 2016 = 100)")
    bot.set_ylabel("Drawdown")
    bot.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    bot.yaxis.set_major_locator(MultipleLocator(5))
    top.yaxis.set_major_locator(MultipleLocator(20))
    lo, hi = w["SP"].index[0], w["SP"].index[-1]
    bot.set_xlim(lo, hi)
    top.set_ylim(top.get_ylim()[0], top.get_ylim()[1] * 1.06)
    _years(bot)
    return style.save(fig, path, placeholder)


# ---------------------------------------------------------------------------------------
def exhibit2(out: dict, path: Path, placeholder: bool) -> Path:
    f = out["frames"]["SP"].loc["2006-01-01":]
    fig, (top, bot) = style.figure(5.2, 2, 1, sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    top.plot(f.index, f["spot"], color=INK, lw=1.0)
    h = f["h"] * 100
    bot.fill_between(h.index, h, 0, step="post", color=NAVY, alpha=0.15, lw=0)
    bot.step(h.index, h, where="post", color=NAVY, lw=0.9)
    for ax in (top, bot):
        ax.axvline(TEST_START, color=TEXT_2, lw=0.8, ls=(0, (3, 2)))
    top.text(TEST_START - pd.Timedelta(days=60), 0.95, "design period", transform=top.get_xaxis_transform(),
             fontsize=9, color=TEXT_2, ha="right", va="top")
    top.text(TEST_START + pd.Timedelta(days=60), 0.95, "test period", transform=top.get_xaxis_transform(),
             fontsize=9, color=TEXT_2, ha="left", va="top")
    style.title(top, "USD/JPY and the SP hedge ratio, 2006-2026")
    top.set_ylabel("USD/JPY")
    top.set_ylim(70, 170)
    bot.set_ylabel("Hedge ratio")
    bot.set_ylim(0, 100)
    bot.yaxis.set_major_locator(MultipleLocator(25))
    bot.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    bot.set_xlim(pd.Timestamp("2006-01-01"), f.index[-1])
    _years(bot)
    return style.save(fig, path, placeholder)


# ---------------------------------------------------------------------------------------
def _blocks(frame: pd.DataFrame, step: int = 21) -> pd.DataFrame:
    """Non-overlapping 21-day periods in the test window: JPY wealth return and USD/JPY change, in %."""
    f = mt.window(frame, *TEST_END[:1]).iloc[::step]
    return pd.DataFrame({"ret": f["wealth_jpy"].pct_change() * 100, "dS": f["spot"].pct_change() * 100}).dropna()


def exhibit3(out: dict, path: Path, placeholder: bool) -> Path:
    """Investor's 21-day return against the 21-day USD/JPY change, binned means."""
    spec = [("H0", "Unhedged", INK, 1.1), ("H-matched", "H-matched", STEEL, 1.6), ("SP", "SP", NAVY, 2.0)]
    blk = {n: _blocks(out["frames"][n]) for n, *_ in spec}
    base = blk["SP"]
    fig, ax = style.figure(4.8)
    ax.grid(True, axis="both")
    ax.scatter(base["dS"], base["ret"], s=12, color=NAVY, alpha=0.25, lw=0, label="SP, each period")
    bins = pd.qcut(base["dS"], BIN_EDGES, labels=False)
    xm = base["dS"].groupby(bins).mean()
    for n, label, col, lw in spec:
        ym = blk[n]["ret"].groupby(bins).mean()
        ax.plot(xm, ym, color=col, lw=lw, marker="o", ms=4, label=f"{label}, bin mean")
    ax.axhline(0, color="#888888", lw=0.8, zorder=1)
    ax.axvline(0, color="#888888", lw=0.8, zorder=1)
    handles, labels = ax.get_legend_handles_labels()
    order = [3, 2, 1, 0]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left")
    style.title(ax, "21-day yen return against the USD/JPY move, 2016-2026")
    ax.set_xlabel("USD/JPY change over the period")
    ax.set_ylabel("Investor return (JPY)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=9))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    return style.save(fig, path, placeholder)


# ---------------------------------------------------------------------------------------
def exhibit4(out: dict, path: Path, placeholder: bool) -> Path:
    """Episode returns as a dot plot: one row per episode, one marker per strategy."""
    eps = out["episodes"]
    n = len(eps)
    spec = [("H0", "Unhedged", dict(marker="o", s=34, facecolor="white", edgecolor=INK, lw=1.0)),
            ("H100", "Fully hedged", dict(marker="o", s=30, facecolor=LIGHT, edgecolor=LIGHT, lw=0)),
            ("H-matched", "H-matched", dict(marker="o", s=38, facecolor=STEEL, edgecolor=STEEL, lw=0)),
            ("SP", "SP", dict(marker="o", s=44, facecolor=NAVY, edgecolor=NAVY, lw=0))]
    vals = eps[[s for s, *_ in spec]] * 100
    labels = [f"{e}\n{pd.Timestamp(a):%b %Y}" + ("" if pd.Timestamp(a).to_period("M") == pd.Timestamp(b).to_period("M")
                                                  else f" to {pd.Timestamp(b):%b %Y}")
              for e, a, b in zip(eps["episode"], eps["from"], eps["to"])]
    fig, ax = style.figure(4.6)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    y = np.arange(n)
    ax.hlines(y, vals.min(axis=1), vals.max(axis=1), color=GRID_LINE, lw=1.2, zorder=1)
    for name, label, kw in spec:
        ax.scatter(vals[name], y, zorder=3, label=label, **kw)
    ax.axvline(0, color="#888888", lw=0.8, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, linespacing=1.25)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(n - 0.4, -0.6)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Return in JPY over the episode")
    handles, labs = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labs[::-1], loc="lower left", ncol=2, handletextpad=0.3, columnspacing=1.4,
              borderaxespad=0.8)
    style.title(ax, "Returns in the six pre-registered stress episodes")
    return style.save(fig, path, placeholder)


GRID_LINE = "#D5D9DD"


# ---------------------------------------------------------------------------------------
def exhibit5(out: dict, path: Path, placeholder: bool) -> Path:
    """Hedge ratio and forward gamma against spot, at the current strike, vol and tenor."""
    g, mk = out["greeks"], out["market"]
    last = g.iloc[-1]
    K, sigma, tau = float(last["strike"]), float(last["sigma"]), float(last["tau"])
    rj, rf = float(mk.r_jpy.iloc[-1]), float(mk.r_usd.iloc[-1]) + float(mk.basis)
    spot = float(mk.close.iloc[-1])
    S = np.linspace(K * 0.86, K * 1.14, 400)
    fig, (top, bot) = style.figure(5.2, 2, 1, sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    curves = [(1.0, "1y tenor (at reset)", STEEL, (0, (4, 2)), 1.1), (tau, f"{tau:.2f}y tenor (today)", NAVY, "-", 1.8)]
    for t, label, col, ls, lw in curves:
        top.plot(S, -gk.put_forward_delta(S, K, t, sigma, rj, rf) * 100, color=col, ls=ls, lw=lw, label=label)
        bot.plot(S, forward_gamma(S, K, t, sigma, rj, rf) * 100, color=col, ls=ls, lw=lw)
    d_now = -gk.put_forward_delta(spot, K, tau, sigma, rj, rf) * 100
    g_now = forward_gamma(spot, K, tau, sigma, rj, rf) * 100
    top.plot([spot], [d_now], "o", color=NAVY, ms=6, zorder=5)
    bot.plot([spot], [g_now], "o", color=NAVY, ms=6, zorder=5)
    top.annotate(f"spot {spot:.1f}\nhedge {d_now:.0f}%", (spot, d_now), xytext=(8, 6), textcoords="offset points",
                 fontsize=9, color=NAVY, va="bottom")
    for ax in (top, bot):
        ax.axvline(K, color=AMBER, lw=0.9, ls=(0, (3, 2)))
    top.text(K + 0.5, 0.97, f"strike {K:.1f}", transform=top.get_xaxis_transform(), color=AMBER, fontsize=9,
             ha="left", va="top")
    top.legend(loc="upper right")
    style.title(top, f"Hedge ratio and gamma against spot (vol {sigma * 100:.1f}%)")
    top.set_ylabel("Hedge ratio")
    top.set_ylim(0, 100)
    top.yaxis.set_major_locator(MultipleLocator(25))
    top.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    bot.set_ylabel("Gamma (pp per yen)")
    bot.set_ylim(0, None)
    bot.set_xlabel("USD/JPY spot")
    bot.set_xlim(S[0], S[-1])
    bot.xaxis.set_major_locator(MultipleLocator(5))
    return style.save(fig, path, placeholder)


# ---------------------------------------------------------------------------------------
def exhibit6(out: dict, path: Path, placeholder: bool) -> Path:
    """Forest plot of the primary endpoint and the robustness checks, SP minus H-matched."""
    p = out["primary"]
    rb = out["robust"]
    rb = rb[~rb["check"].isin(["costs x1", "basis 30bp"])]
    names = {"costs x2": "Costs x2", "costs x4": "Costs x4", "basis 0bp": "Basis 0bp", "basis 60bp": "Basis 60bp",
             "basis 100bp": "Basis 100bp", "next-close execution": "Trade at next close"}
    rows = [("Primary", p["d_cvar"] * 100, p["d_cvar_ci"][0] * 100, p["d_cvar_ci"][1] * 100,
             p["d_sharpe"], *p["d_sharpe_ci"])]
    for _, r in rb.iterrows():
        rows.append((names.get(r["check"], r["check"]), r["d_cvar"] * 100, r["d_cvar_ci"][0] * 100,
                     r["d_cvar_ci"][1] * 100, r["d_sharpe"], *r["d_sharpe_ci"]))
    n = len(rows)
    fig, (a1, a2) = style.figure(4.0, 1, 2, sharey=True)
    panels = [(a1, 1, "Change in tail loss (CVaR 5%, pp)", _fmt(1, signed=True)),
              (a2, 4, "Change in Sharpe ratio", _fmt(2, signed=True))]
    for ax, c0, label, fm in panels:
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        for i, row in enumerate(rows):
            v, lo, hi = row[c0], row[c0 + 1], row[c0 + 2]
            col = NAVY if i == 0 else STEEL
            ax.plot([lo, hi], [i, i], color=col, lw=1.6, solid_capstyle="butt")
            ax.plot([v], [i], "o", color=col, ms=6 if i == 0 else 5)
        ax.axvline(0, color=INK, lw=0.8, zorder=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(fm)
        ax.set_xlabel(label)
        ax.set_ylim(n - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    a1.set_yticks(range(n))
    a1.set_yticklabels([r[0] for r in rows])
    a1.get_yticklabels()[0].set_fontweight("bold")
    fig.suptitle("SP minus H-matched, 2016-2026: point estimate and 95% bootstrap interval",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    return style.save(fig, path, placeholder)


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
    fig, ax = style.figure(4.2)
    bw = 0.36
    allv = [v for c in comp.values() for v in c.values()]
    span = max(max(allv), 0) - min(min(allv), 0)
    for j, (name, col) in enumerate(spec):
        x = np.arange(len(groups)) + (j - 0.5) * bw
        vals = [comp[name][g] for g in groups]
        ax.bar(x, vals, width=bw * 0.92, color=col, lw=0, label=name, zorder=3)
        for xi, v in zip(x, vals):
            ax.annotate(style.bp(v), (xi, v), xytext=(0, 3 if v >= 0 else -3), textcoords="offset points",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, color=TEXT_2)
    ax.axhline(0, color="#888888", lw=0.8, zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylim(min(min(allv), 0) - span * 0.10, max(max(allv), 0) + span * 0.08)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: style.bp(v, signed=True)))
    ax.set_ylabel("bp a year")
    ax.legend(loc="lower left")
    style.title(ax, "Where the hedge cost comes from, 2016-2026")
    return style.save(fig, path, placeholder)


# ---------------------------------------------------------------------------------------
def captions(out: dict) -> dict[str, str]:
    """Figure captions for results.md (the notes that used to sit in chart footers)."""
    f = out["frames"]
    dd = ", ".join(f"{n} {_signed(_maxdd(_test_wealth(f[n])), 1, '%')}" for n in ("SP", "H-matched", "H0", "H100"))
    g, mk = out["greeks"].iloc[-1], out["market"]
    h100 = out["episodes"]["H100"] * 100
    return {
        "fig1_wealth_drawdown.png":
            f"JPY wealth indexed to 100 on 1 Jan 2016, and decline from the running peak. H-matched holds SP's "
            f"average test-period hedge ratio as a constant. Maximum drawdown: {dd}.",
        "fig2_hedge_ratio.png":
            "USD/JPY at the 17:00 New York close and the SP hedge ratio. Kappa was chosen on 2006-2015 only; "
            "2016 onwards is the test period.",
        "fig3_convexity.png":
            f"Non-overlapping 21-day periods in the test window ({len(_blocks(f['SP']))} periods). Lines join mean "
            "returns in eight bins of USD/JPY change; the outer bins hold the 6% most extreme periods.",
        "fig4_episodes.png":
            "JPY return from the last close before each episode to its end. Fully hedged returned "
            f"{_signed(h100.min(), 1, '%')} to {_signed(h100.max(), 1, '%')} in every episode.",
        "fig5_delta_profile.png":
            f"Hedge ratio is the put's forward delta, gamma is its slope. Strike {g['strike']:.1f}, volatility "
            f"{g['sigma'] * 100:.1f}%, rates as of {mk.close.index[-1]:%d %b %Y}.",
        "fig6_robustness.png":
            "Tail loss is the average of the worst 5% of non-overlapping 21-day periods. Negative tail-loss "
            "change means SP lost less. Stationary block bootstrap, mean block 21 days, 10,000 draws.",
        "fig7_cost_of_protection.png":
            "Basis points a year on average USD asset value, in JPY. Carry is the cost of the forward points; "
            "hedge price P&L is forward P&L before carry; net is carry plus price P&L plus trading costs.",
    }


def make_all(out: dict, out_dir: Path, placeholder: bool) -> list[Path]:
    d = Path(out_dir) / "charts"
    d.mkdir(parents=True, exist_ok=True)
    fns = [("fig1_wealth_drawdown.png", exhibit1), ("fig2_hedge_ratio.png", exhibit2),
           ("fig3_convexity.png", exhibit3), ("fig4_episodes.png", exhibit4),
           ("fig5_delta_profile.png", exhibit5), ("fig6_robustness.png", exhibit6),
           ("fig7_cost_of_protection.png", exhibit7)]
    paths = [fn(out, d / name, placeholder) for name, fn in fns]
    plt.close("all")
    return paths


# --- addendum figures (prereg-v1.1/1.2), drawn from outputs/extras.pkl ----------------------------
def figure8(x: dict, path: Path, placeholder: bool) -> Path:
    """Theta at the forecast vol against gamma on realised moves, per calendar year."""
    a = x["predeclared"]["attribution_annual"]
    years = a.index.to_numpy()
    fig, ax = style.figure(4.4)
    w = 0.38
    ax.bar(years - w / 2, -a["theta"], width=w * 0.95, color=STEEL, label="Theta at HAR vol (paid by a put buyer)")
    ax.bar(years + w / 2, a["gamma"], width=w * 0.95, color=NAVY, label="Gamma on realised moves (paid by the replicator)")
    ax.axvline(2015.5, color=TEXT_2, lw=0.8, ls=(0, (3, 2)))
    ax.text(2015.6, 0.78, "test period", transform=ax.get_xaxis_transform(), fontsize=9, color=TEXT_2, va="top")
    ax.set_xticks(years[::2])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(years[0] - 0.7, years[-1] + 0.7)
    ax.set_ylabel("bp of notional")
    ax.set_ylim(0, max((-a["theta"]).max(), a["gamma"].max()) * 1.3)
    ax.legend(loc="upper left", ncol=1)
    style.title(ax, "Cost of the reference put each year, 2006-2026")
    return style.save(fig, path, placeholder)


def figure9(x: dict, path: Path, placeholder: bool) -> Path:
    """Quarterly realised vol of the 1-year forward against the average HAR forecast."""
    q = x["predeclared"]["quarterly_vol"].iloc[1:-1] * 1
    test = q.index >= TEST_START
    fig, ax = style.figure(4.8)
    ax.grid(True, axis="both")
    ax.scatter(q.loc[~test, "har"] * 100, q.loc[~test, "realised"] * 100, s=22, color=LIGHT, label="2006-2015", zorder=3)
    ax.scatter(q.loc[test, "har"] * 100, q.loc[test, "realised"] * 100, s=24, color=NAVY, label="2016-2026", zorder=4)
    hi = float(max(q["har"].max(), q["realised"].max()) * 100 * 1.05)
    ax.plot([0, hi], [0, hi], color="#888888", lw=0.8, zorder=2)
    ax.text(hi * 0.62, hi * 0.66, "realised = forecast", rotation=45, fontsize=9, color=TEXT_2, ha="center",
            va="center", rotation_mode="anchor")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Average HAR forecast over the quarter")
    ax.set_ylabel("Realised volatility")
    ax.legend(loc="upper left")
    style.title(ax, "Realised against forecast USD/JPY volatility, by quarter")
    return style.save(fig, path, placeholder)


def figure10(x: dict, path: Path, placeholder: bool) -> Path:
    """Exploratory: SP minus H-matched return per calendar year."""
    ys = x["exploratory"]["year_split"]
    fig, ax = style.figure(3.8)
    cols = [NAVY if v >= 0 else STEEL for v in ys["diff_pt"]]
    ax.bar(ys.index, ys["diff_pt"], color=cols, width=0.7, zorder=3)
    ax.axhline(0, color="#888888", lw=0.8, zorder=4)
    for yr, v in ys["diff_pt"].items():
        ax.annotate(_signed(v, 1), (yr, v), xytext=(0, 3 if v >= 0 else -3), textcoords="offset points",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, color=TEXT_2)
    ax.set_xticks(ys.index)
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("Percentage points")
    lo, hi = ys["diff_pt"].min(), ys["diff_pt"].max()
    ax.set_ylim(lo - 1.0, hi + 1.0)
    style.title(ax, "SP return minus H-matched return, by year (exploratory)")
    return style.save(fig, path, placeholder)


def figure11(x: dict, out: dict, path: Path, placeholder: bool) -> Path:
    """Context: SP's hedge ratio next to Japanese life insurers' reported hedge ratios."""
    h = out["frames"]["SP"]["h"].loc["2016-01-01":] * 100
    lif = x["exploratory"]["lifers"]["lifers"] * 100
    fig, ax = style.figure(4.0)
    ax.step(h.index, h, where="post", color=NAVY, lw=0.9, alpha=0.9, label="SP hedge ratio (daily)")
    ax.plot(lif.index, lif, color=AMBER, lw=0.9, ls=(0, (2, 2)), marker="o", ms=5,
            label="Nine large life insurers, reported")
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_locator(MultipleLocator(25))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_ylabel("Hedge ratio")
    ax.set_xlim(h.index[0], h.index[-1])
    _years(ax)
    ax.legend(loc="upper left", ncol=2)
    style.title(ax, "SP hedge ratio and Japanese life insurers' hedge ratios (context)")
    return style.save(fig, path, placeholder)


def make_extras(out: dict, x: dict, out_dir: Path, placeholder: bool) -> list[Path]:
    d = Path(out_dir) / "charts"
    d.mkdir(parents=True, exist_ok=True)
    paths = [figure8(x, d / "fig8_greeks_cost.png", placeholder),
             figure9(x, d / "fig9_vol_forecast.png", placeholder),
             figure10(x, d / "fig10_year_split.png", placeholder),
             figure11(x, out, d / "fig11_lifers.png", placeholder)]
    plt.close("all")
    return paths
