"""House style for Weekend Mark exhibits: sell-side look, one palette, one page frame.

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
INK = "#111418"      # real FX
NAVY = "#12355B"     # crypto-implied, the mark
STEEL = "#8C949C"    # Friday close, baselines
AMBER = "#C27A0E"    # events, the single highlight
SHADE = "#F2F4F6"    # FX-closed period
GRID = "#D9DCE0"
TEXT_2 = "#444B52"   # tick and axis text, darker than STEEL for legibility
NAVY_TINT = "#CBD5E1"  # light navy for filled ranges

SOURCE = "Source: HistData, FRED, Hedge Delta calculations."
SYNTH_PREFIX = "Synthetic data for illustration. "
SIGNATURE = "Hedge Delta | Arham Jain"

EXHIBIT_SIZE = (6.0, 3.375)   # 1200x675 px at 200 dpi
SHEET_SIZE = (5.4, 6.75)      # 1080x1350 px at 200 dpi
DPI = 200

RC = {
    "figure.figsize": EXHIBIT_SIZE, "figure.dpi": DPI, "savefig.dpi": DPI,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 8.5, "axes.labelcolor": TEXT_2,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "xtick.color": STEEL, "ytick.color": STEEL,
    "xtick.labelcolor": TEXT_2, "ytick.labelcolor": TEXT_2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.linewidth": 0.8,
    "ytick.left": False, "ytick.right": True, "ytick.labelleft": False, "ytick.labelright": True,
    "xtick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 0,
    "ytick.major.pad": 4,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "axes.unicode_minus": True,
    "lines.linewidth": 1.3, "lines.solid_capstyle": "butt", "lines.solid_joinstyle": "miter",
    "lines.markersize": 3.5,
    "legend.frameon": False, "legend.fontsize": 7.5, "legend.loc": "upper left",
    "axes.prop_cycle": cycler(color=[NAVY, STEEL, AMBER, INK]),
}


def apply() -> None:
    plt.rcParams.update(RC)


# --- number formats ----------------------------------------------------------------------
def bp(value: float, signed: bool = True) -> str:
    """Basis points, no decimals, true minus: +157, −42, 0."""
    if value is None or not np.isfinite(value):
        return "n/a"
    r = int(round(value))
    if r == 0:
        return "0"
    text = f"{abs(r):,}"
    return (("+" if r > 0 else "−") if signed else ("−" if r < 0 else "")) + text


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

    MARGIN = 0.3

    def __init__(self, title: str, units: str, note: str = "", synthetic: bool = False,
                 size: tuple[float, float] = EXHIBIT_SIZE, title_size: float = 12):
        apply()
        self.fig = plt.figure(figsize=size, dpi=DPI)
        self.w, self.h = size
        self.title, self.units, self.synthetic = title, units, synthetic
        self.title_size = title_size
        src = (SYNTH_PREFIX if synthetic else "") + SOURCE
        self.src_lines = textwrap.wrap(src, 78)
        self.note_lines = textwrap.wrap(note, 100) if note else []
        self.block_bottom = 0.60   # y of the hairline under the title block, inches from top

    # inches helpers
    def fx(self, inches: float) -> float:
        return inches / self.w

    def fy(self, inches: float) -> float:
        return inches / self.h

    @property
    def foot_height(self) -> float:
        return 0.10 + 0.12 * (len(self.src_lines) + len(self.note_lines))

    def rect(self, left: float = 0.30, right: float = 0.52, top: float = 0.14, bottom: float = 0.32,
             above: float = 0.0) -> list[float]:
        """Axes rectangle (figure fractions). left/right: margins; top: gap under the hairline;
        bottom: room for tick labels above the footer; above: extra room (legend row)."""
        b = self.foot_height + bottom
        t = self.block_bottom + top + above
        return [self.fx(left), self.fy(b), self.fx(self.w - left - right), self.fy(self.h - t - b)]

    def axes(self, **kw):
        return self.fig.add_axes(self.rect(**kw))

    def _fit(self, text, size: float, max_in: float, renderer) -> None:
        while size > 9.5 and text.get_window_extent(renderer).width / DPI > max_in:
            size -= 0.25
            text.set_fontsize(size)

    def finish(self, path: Path) -> Path:
        fig, m = self.fig, self.MARGIN
        renderer = fig.canvas.get_renderer()
        # Title block
        t = fig.text(self.fx(m), 1 - self.fy(0.17), self.title, fontsize=self.title_size,
                     fontweight="bold", color=INK, ha="left", va="top")
        self._fit(t, self.title_size, self.w - 2 * m - (1.0 if self.synthetic else 0), renderer)
        fig.text(self.fx(m), 1 - self.fy(0.39), self.units, fontsize=8.5, color=STEEL, ha="left", va="top")
        fig.add_artist(plt.Line2D([self.fx(m), 1 - self.fx(m)], [1 - self.fy(self.block_bottom)] * 2,
                                  color=INK, lw=0.8, transform=fig.transFigure))
        if self.synthetic:
            fig.text(1 - self.fx(m), 1 - self.fy(0.17), "SYNTHETIC DATA", fontsize=7, color=STEEL,
                     ha="right", va="top",
                     bbox=dict(boxstyle="square,pad=0.35", facecolor="white", edgecolor=STEEL, lw=0.5))
        # Footer: note lines above the source lines, signature bottom-right
        y = 0.10
        for line in reversed(self.src_lines):
            fig.text(self.fx(m), self.fy(y), line, fontsize=7.5, color=STEEL, ha="left", va="bottom")
            y += 0.12
        fig.text(1 - self.fx(m), self.fy(0.10), SIGNATURE, fontsize=7.5, color=STEEL, ha="right", va="bottom")
        for line in reversed(self.note_lines):
            fig.text(self.fx(m), self.fy(y), line, fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
            y += 0.12
        path = Path(path)
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
        return path


# --- small helpers -----------------------------------------------------------------------
def event_line(ax, x, letter: str, ymax: float = 1.0) -> None:
    """Thin amber vertical line with a letter tag at the top (x in data units)."""
    ax.axvline(x, color=AMBER, lw=0.8, zorder=2)
    ax.text(x, ymax, f" {letter}", transform=ax.get_xaxis_transform(), color=AMBER, fontsize=8,
            fontweight="bold", ha="left", va="top", zorder=6)


def legend_above(ax, handles, labels, ncol: int | None = None):
    return ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(-0.005, 1.01), ncol=ncol or len(labels),
                     columnspacing=1.4, handlelength=1.6, handletextpad=0.5, borderaxespad=0)


def sq_marker(color: str, label: str | None = None):
    return plt.Line2D([], [], marker="s", ls="", color=color, markersize=4, label=label)


def line_key(color: str, ls="-", lw=1.3):
    return plt.Line2D([], [], color=color, ls=ls, lw=lw)
