"""Shared npj Spintronics figure style (paper/showcase/Claude-SD_논문_Figure_수정_지침.md).

Import and call `apply()` once per script before creating figures, use
`panel_label(ax, 'a')` for multi-panel labels, `SOLVER` for the fixed
color/marker/linestyle map (Appendix A), and `savefig(fig, name)` to emit
both a vector PDF and a 600-dpi PNG with the canonical Fig*-prefixed name
used by paper/tex/main.tex.
"""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

FIGDIR = pathlib.Path(__file__).parent

# --- Part 0-1: figure width (inches) ---
SINGLE_COL = 3.50
DOUBLE_COL = 7.20

# --- Appendix A: solver color/marker/linestyle map (Okabe-Ito colorblind-safe) ---
SOLVER = {
    "csd_f64":  dict(color="#0072B2", ls="-",  marker="o", label="Claude-SD (float64)"),
    "csd_f32":  dict(color="#0072B2", ls="--", marker=None, label="Claude-SD (float32)"),
    "mumax3":   dict(color="#D55E00", ls="-.", marker="s", label="mumax3"),
    "mumaxp":   dict(color="#CC79A7", ls=":",  marker="^", label=r"mumax$^+$"),
    "mumaxco":  dict(color="#E69F00", ls="--", marker="v", label="MuMax-CO"),
    "oommf":    dict(color="#009E73", ls="--", marker="D", label="OOMMF"),
    "theory":   dict(color="#000000", ls=":",  marker=None, label="theory"),
}
SOLVER_ORDER = ["csd_f64", "csd_f32", "mumax3", "mumaxp", "mumaxco", "oommf", "theory"]

# --- Fixed magnetization-component colors (mx/my/mz), used in ANY figure that
# plots multiple m components together. Chosen for max pairwise contrast
# (blue / vermillion / green), NOT reused from SOLVER so component identity
# and solver identity are never visually confused.
COMPONENT = {
    "mx": "#0072B2",  # blue
    "my": "#D55E00",  # vermillion
    "mz": "#009E73",  # green
}


def apply():
    """Set global rcParams per Part 0-2/0-6/0-7/0-8."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "font.size": 7,
        "axes.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "lines.markeredgewidth": 0.5,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def auto_minor(ax):
    """Apply AutoMinorLocator(2) to both axes (Part 0-7)."""
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def panel_label(ax, letter, x=-0.15, y=1.05):
    """(a)/(b)/(c)... at the fixed relative position, 9pt bold (Part 0-3)."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top", ha="left")


def no_title(fig):
    """Defensive: strip any title text that slipped through (Part 0-4)."""
    for ax in fig.get_axes():
        ax.set_title("")
    if fig._suptitle is not None:
        fig.suptitle("")


def savefig(fig, name, rasterize_axes=None):
    """Save <name>.pdf (vector) and <name>.png (600 dpi) into paper/figure/.

    rasterize_axes: optional list of Axes whose artists should be
    rasterized (heatmaps/images) while text/lines stay vector (Part 0-10).
    """
    no_title(fig)
    for ax in rasterize_axes or []:
        ax.set_rasterization_zorder(0)
    fig.savefig(FIGDIR / f"{name}.pdf", format="pdf", bbox_inches="tight",
                pad_inches=0.02)
    fig.savefig(FIGDIR / f"{name}.png", dpi=600, bbox_inches="tight",
                pad_inches=0.02)
    print(f"wrote {name}.pdf + {name}.png")
