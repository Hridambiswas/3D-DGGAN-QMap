"""
Shared look for every figure in graphs/ and the manuscript.

Colours follow a validated categorical palette in a fixed order (never
cycled), with an accent-plus-gray emphasis form when one series is the
point. Marks are thin, gridlines are solid hairlines, text uses ink colours
rather than series colours, and every chart with two or more series has a
legend. Figures are written as PDF (vector, for LaTeX) and PNG (for GitHub).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PAPER_FIG = os.path.join(ROOT, "paper", "revision", "figures")

# categorical slots, light mode, in fixed order
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUE, ORANGE, AQUA, YELLOW = SERIES[:4]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
DEEMPH = "#c3c2b7"      # de-emphasised series in the emphasis form

ORGAN_TITLE = {"liver": "Liver", "spine": "Spine", "brain": "Brain"}


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5,
        "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "grid.linestyle": "-",
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "lines.markersize": 5.5, "pdf.fonttype": 42})


def marker_kw(color):
    """Filled marker with a surface-coloured ring, legible over crossing lines."""
    return dict(marker="o", markersize=5.5, markerfacecolor=color,
                markeredgecolor=SURFACE, markeredgewidth=1.2)


def bar(ax, x, h, width, color, base=0.0, radius=None):
    """A column with a rounded data end and a square base."""
    if h <= base:
        return
    r = radius if radius is not None else min(width * 0.18, (h - base) * 0.45)
    # square lower part first, without antialiasing, so no seam shows where
    # it meets the rounded top drawn over it
    ax.add_patch(Rectangle((x - width / 2, base), width, (h - base) / 2, linewidth=0,
                           facecolor=color, antialiased=False, zorder=2))
    ax.add_patch(FancyBboxPatch((x - width / 2, base), width, h - base, linewidth=0,
                                boxstyle=f"round,pad=0,rounding_size={r}", facecolor=color,
                                mutation_aspect=_aspect(ax), zorder=2))


def _aspect(ax):
    """Data-units aspect so rounded corners look round on screen."""
    fig = ax.figure
    fig.canvas.draw_idle()
    bb = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return ((y1 - y0) / max(bb.height, 1)) / ((x1 - x0) / max(bb.width, 1))


def whisker(ax, x, lo, hi, color=INK2, lw=0.8):
    ax.plot([x, x], [lo, hi], color=color, lw=lw, solid_capstyle="butt", zorder=4)


def ref_line(ax, y, label, where="right-below", color=MUTED):
    """A labelled horizontal reference (nominal level, baseline): solid
    hairline, label placed at one end above or below it, wherever no data
    line crosses."""
    ax.axhline(y, color=color, lw=0.8, zorder=1)
    side, vert = where.split("-")
    x = 0.99 if side == "right" else 0.01
    ax.annotate(label, xy=(x, y), xycoords=("axes fraction", "data"),
                xytext=(0, 2 if vert == "above" else -2), textcoords="offset points",
                ha="right" if side == "right" else "left",
                va="bottom" if vert == "above" else "top", fontsize=7, color=INK2)


def fit_ylim(ax, values, pad=0.08):
    """Y limits that include every value (data and reference lines) with padding."""
    lo, hi = min(values), max(values)
    span = (hi - lo) or abs(hi) or 1.0
    ax.set_ylim(lo - pad * span, hi + pad * span)


def save(fig, name, folder, paper=False):
    """Write <folder>/<name>.png (and .pdf into the manuscript if paper)."""
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, f"{name}.png"), dpi=200, bbox_inches="tight")
    if paper:
        os.makedirs(PAPER_FIG, exist_ok=True)
        fig.savefig(os.path.join(PAPER_FIG, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)
