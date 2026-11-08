"""House style for the Hedge Delta exhibits: sell-side look, one palette, one page frame.

Everything visual that is shared lives here (palette, rcParams, title block, source line,
synthetic tag, event markers, number formats). charts.py only draws data.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from cycler import cycler  # noqa: E402

# --- palette ---------------------------------------------------------------------------
INK = "#111418"      # primary text, unhedged line
NAVY = "#12355B"     # SP, the strategy
STEEL = "#8C949C"    # baselines
AMBER = "#C27A0E"    # events, strike, the single highlight
SHADE = "#EEF0F3"    # episode shading
GRID = "#D9DCE0"
TEXT_2 = "#444B52"   # tick and axis text, darker than STEEL for legibility
NAVY_TINT = "#CBD5E1"  # light navy for filled ranges

SOURCE = "Source: HistData, FRED, Hedge Delta calculations."
SYNTH_PREFIX = "Synthetic data for illustration. "
SIGNATURE = "Hedge Delta | Arham Jain"

EXHIBIT_SIZE = (8.0, 5.0)   # 1600x1000 px at 200 dpi
DPI = 200

RC = {
    "figure.figsize": EXHIBIT_SIZE, "figure.dpi": DPI, "savefig.dpi": DPI,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 11, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.labelcolor": TEXT_2,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "xtick.color": STEEL, "ytick.color": STEEL,
    "xtick.labelcolor": TEXT_2, "ytick.labelcolor": TEXT_2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.linewidth": 0.9,
    "ytick.left": False, "ytick.right": True, "ytick.labelleft": False, "ytick.labelright": True,
    "xtick.direction": "out", "xtick.major.size": 3.5, "ytick.major.size": 0,
    "ytick.major.pad": 5,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.unicode_minus": True,
    "lines.linewidth": 1.6, "lines.solid_capstyle": "butt", "lines.solid_joinstyle": "miter",
    "lines.markersize": 5,
    "legend.frameon": False, "legend.fontsize": 11, "legend.loc": "upper left",
    "axes.prop_cycle": cycler(color=[NAVY, STEEL, AMBER, INK]),
}

TITLE_SIZE = 16
UNITS_SIZE = 10.5
FOOT_SIZE = 9
FOOT_LEAD = 0.16     # inches between footer lines


def apply() -> None:
    plt.rcParams.update(RC)


# --- number formats ----------------------------------------------------------------------
def bp(value: float, signed: bool = True) -> str:
    """Basis points, no decimals, true minus: +157, \u221242, 0."""
    if value is None or not np.isfinite(value):
        return "n/a"
    r = int(round(value))
    if r == 0:
        return "0"
    text = f"{abs(r):,}"
    return (("+" if r > 0 else "\u2212") if signed else ("\u2212" if r < 0 else "")) + text


def px(value: float, digits: int = 2) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{value:,.{digits}f}"


def day(ts) -> str:
    return f"{ts:%d %b %Y}"


def letters(n: int) -> list[str]:
    return [chr(ord("A") + i) for i in range(n)]


# --- page frame --------------------------------------------------------------------------
class Page:
    """A figure with the house title block, footer and (optionally) the synthetic tag.

    Geometry is in inches from the page edge, so every exhibit shares the same margins.
    Draw into axes made with `rect(...)`, then call `finish()` once.
    """

    MARGIN = 0.4

    def __init__(self, title: str, units: str, note: str = "", synthetic: bool = False,
                 size: tuple[float, float] = EXHIBIT_SIZE, title_size: float = TITLE_SIZE):
        apply()
        self.fig = plt.figure(figsize=size, dpi=DPI)
        self.w, self.h = size
        self.title, self.units, self.synthetic = title, units, synthetic
        self.title_size = title_size
        src = (SYNTH_PREFIX if synthetic else "") + SOURCE
        self.src_lines = textwrap.wrap(src, 70)
        self.note_lines = textwrap.wrap(note, 112) if note else []
        self.block_bottom = 0.86   # y of the hairline under the title block, inches from top

    # inches helpers
    def fx(self, inches: float) -> float:
        return inches / self.w

    def fy(self, inches: float) -> float:
        return inches / self.h

    @property
    def foot_height(self) -> float:
        return 0.12 + FOOT_LEAD * (len(self.src_lines) + len(self.note_lines))

    def rect(self, left: float = 0.40, right: float = 0.62, top: float = 0.14, bottom: float = 0.38,
             above: float = 0.0) -> list[float]:
        """Axes rectangle (figure fractions). left/right: margins; top: gap under the hairline;
        bottom: room for tick labels above the footer; above: extra room (legend row)."""
        b = self.foot_height + bottom
        t = self.block_bottom + top + above
        return [self.fx(left), self.fy(b), self.fx(self.w - left - right), self.fy(self.h - t - b)]

    def axes(self, **kw):
        return self.fig.add_axes(self.rect(**kw))

    @staticmethod
    def _fit(text, size: float, floor: float, max_in: float, renderer) -> None:
        while size > floor and text.get_window_extent(renderer).width / DPI > max_in:
            size -= 0.25
            text.set_fontsize(size)

    def finish(self, path: Path) -> Path:
        fig, m = self.fig, self.MARGIN
        renderer = fig.canvas.get_renderer()
        room = self.w - 2 * m
        t = fig.text(self.fx(m), 1 - self.fy(0.18), self.title, fontsize=self.title_size,
                     fontweight="bold", color=INK, ha="left", va="top")
        self._fit(t, self.title_size, 15, room - (1.4 if self.synthetic else 0), renderer)
        u = fig.text(self.fx(m), 1 - self.fy(0.54), self.units, fontsize=UNITS_SIZE, color=TEXT_2,
                     ha="left", va="top")
        self._fit(u, UNITS_SIZE, 10, room, renderer)
        fig.add_artist(plt.Line2D([self.fx(m), 1 - self.fx(m)], [1 - self.fy(self.block_bottom)] * 2,
                                  color=INK, lw=0.9, transform=fig.transFigure))
        if self.synthetic:
            fig.text(1 - self.fx(m), 1 - self.fy(0.20), "SYNTHETIC DATA", fontsize=9, color=TEXT_2,
                     ha="right", va="top",
                     bbox=dict(boxstyle="square,pad=0.35", facecolor="white", edgecolor=TEXT_2, lw=0.6))
        # Footer: note lines above the source lines, signature bottom-right
        y = 0.12
        for line in reversed(self.src_lines):
            fig.text(self.fx(m), self.fy(y), line, fontsize=FOOT_SIZE, color=TEXT_2, ha="left", va="bottom")
            y += FOOT_LEAD
        fig.text(1 - self.fx(m), self.fy(0.12), SIGNATURE, fontsize=FOOT_SIZE, color=TEXT_2, ha="right",
                 va="bottom")
        for line in reversed(self.note_lines):
            fig.text(self.fx(m), self.fy(y), line, fontsize=FOOT_SIZE, color=TEXT_2, ha="left", va="bottom")
            y += FOOT_LEAD
        path = Path(path)
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
        return path


# --- small helpers -----------------------------------------------------------------------
def legend_above(ax, handles, labels, ncol: int | None = None):
    return ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(-0.005, 1.02), ncol=ncol or len(labels),
                     columnspacing=1.6, handlelength=1.8, handletextpad=0.5, borderaxespad=0)


def sq_marker(color: str, label: str | None = None):
    return plt.Line2D([], [], marker="s", ls="", color=color, markersize=6, label=label)


def line_key(color: str, ls="-", lw=1.6):
    return plt.Line2D([], [], color=color, ls=ls, lw=lw)
