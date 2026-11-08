"""Shared plot settings: colours, rcParams, figure setup and saving."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from cycler import cycler  # noqa: E402

INK = "#222222"
NAVY = "#1F4E79"     # SP
STEEL = "#9AA1A8"    # baselines
AMBER = "#C0782A"    # strike / highlights
SHADE = "#F1F1F1"
GRID = "#E4E4E4"
TEXT_2 = "#555555"

SOURCE = "Data: HistData (USD/JPY 1-minute), FRED (DTB3, IR3TIB01JPM156N)."
SYNTH_PREFIX = "Placeholder data, not real results. "

WIDTH = 8.0
DPI = 200

RC = {
    "figure.dpi": DPI, "savefig.dpi": DPI,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.8,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.unicode_minus": True,
    "lines.linewidth": 1.4,
    "legend.frameon": False, "legend.fontsize": 9.5,
    "axes.prop_cycle": cycler(color=[NAVY, STEEL, AMBER, INK]),
}


def apply() -> None:
    plt.rcParams.update(RC)


def bp(value: float, signed: bool = True) -> str:
    """Basis points, no decimals, true minus sign."""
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


def figure(height: float = 4.4, nrows: int = 1, ncols: int = 1, **kw):
    apply()
    fig, axes = plt.subplots(nrows, ncols, figsize=(WIDTH, height), layout="constrained", **kw)
    fig.get_layout_engine().set(h_pad=0.06, w_pad=0.06, hspace=0.04)
    return fig, axes


def title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=12, fontweight="bold", pad=10)


def save(fig, path: Path, placeholder: bool = False) -> Path:
    if placeholder:
        fig.text(0.995, 0.995, "placeholder data", ha="right", va="top", fontsize=8, color="#B03A2E")
    path = Path(path)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path
