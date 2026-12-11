"""Fig. 3: four-solver throughput with the same Heun scheme in every code (float32, T = 0).

Reads benchmarks/results/heun_matched/dyn.json (one session, 2026-12-11).
(a) the SP#4 grid and the three-dimensional grids; (b) two-dimensional grids.
"""
import json, pathlib, sys
H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import npj_style as sty
sty.apply()
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 12, "xtick.labelsize": 10.5,
                     "ytick.labelsize": 10.5, "legend.fontsize": 10.5})
ROOT = next(p for p in H.parents if (p / "benchmarks/results").is_dir())
rec = [r for r in json.loads((ROOT / "benchmarks/results/heun_matched/dyn.json").read_text())["records"]
       if r["integrator"] == "heun"]
SERIES = [("claude-sd", "Claude-SD", "#0072B2", "-", "o"), ("mumax-co", "MuMax-CO (CUDA graph)", "#E69F00", "--", "v"),
          ("mumax3", "mumax3", "#D55E00", "-.", "s"), ("mumax+", r"mumax$^+$", "#CC79A7", ":", "^")]


def panel(letter, name, keep, band=None):
    fig, ax = plt.subplots(figsize=(sty.SINGLE_COL * 2.55, sty.SINGLE_COL * 1.6))
    for key, lab, col, ls, mk in SERIES:
        pts = sorted((r["cells"], r["ms_step"] / 2) for r in rec if r["solver"] == key and keep(r["grid"]))
        ax.loglog(*zip(*pts), marker=mk, ls=ls, color=col, label=lab, mec="white", mew=0.5)
    if band:
        ax.axvspan(*band, color="0.88", zorder=0)
        ax.text((band[0] * band[1]) ** .5, 0.045, "Claude-SD and\nmumax3 cross", fontsize=10, color="0.35",
                ha="center", style="italic")
    ax.set_xlabel("cell count"); ax.set_ylabel("ms / field evaluation")
    ax.grid(True, which="major", ls="-", lw=0.4, color="0.85", zorder=1)
    ax.legend(loc="upper left")
    sty.panel_label(ax, letter); ax.texts[-1].set_fontsize(13.5)
    fig.tight_layout(); sty.savefig(fig, name)


panel("a", "Fig3a_throughput", lambda g: g[2] > 1 or g[:2] == [200, 50], band=(129600, 200704))
panel("b", "Fig3b_scenario_bars", lambda g: g[2] == 1, band=(65536, 262144))
