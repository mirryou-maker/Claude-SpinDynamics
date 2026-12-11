# NOTE: copied from benchmarks/ for the paper folder (global rule: figures+scripts co-located).
# Canonical pipeline: benchmarks/paper_figs/ + benchmarks/make_report.py (regenerates from all_solvers.json).
"""F3 — four-solver throughput: crossover curve (3a) + per-scenario bars (3b)."""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import npj_style as sty
sty.apply()
import matplotlib.pyplot as plt

# This figure (main-text Fig. 8) is set +150% vs the standard npj_style
# sizing used elsewhere in the paper, per an explicit request for this
# figure only -- override locally rather than touching npj_style.py.
plt.rcParams.update({
    "font.size": 10.5, "axes.labelsize": 12, "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5, "legend.fontsize": 10.5,
})
_FIG_SCALE = 1.5

ROOT = pathlib.Path(__file__).resolve().parents[4]  # repo root (copied to benchmarks/paper_figs/scirep/figure)
# Primary-GPU campaign of 2026-12-10, v1.3.0 (S1-S5 + crossover grids X1-X4;
# log benchmarks/results/rerun_20261209_v130.log). The 2026-07 store all_solvers.json
# is kept for the other figures/tables that cite it.
data = json.loads((ROOT / "benchmarks/results/all_solvers_v130_20261209.json").read_text())
OUT = pathlib.Path(__file__).parent

# Appendix A palette, extended with a second Claude-SD f32 variant (VkFFT) as a
# lighter, marker-distinct shade of the same blue family.
SERIES = {
    "CS cuFFT_f32": dict(color="#0072B2", ls="--", marker="o", label="Claude-SD cuFFT (f32)"),
    "CS VkFFT_f32":  dict(color="#56B4E9", ls="--", marker="^", label="Claude-SD VkFFT (f32)"),
    "CS cuFFT_f64": dict(color="#0072B2", ls="-",  marker="o", label="Claude-SD cuFFT (f64)"),
    "mumax3":       dict(color="#D55E00", ls="-.", marker="s", label="mumax3"),
    "MuMax-CO":     dict(color="#E69F00", ls="--", marker="v", label="MuMax-CO"),
    "mumax+":       dict(color="#CC79A7", ls=":",  marker="^", label=r"mumax$^+$"),
}

# ============ Fig 3a — crossover curve =======================================
EVALS = {"RK4": 4, "RK45-DP": 6, "Heun": 2, "relax": 1}
DISPLAY = {"mumax-co": "MuMax-CO", "mumax3": "mumax3", "mumax+": "mumax+"}
def lab(r): return f"CS {r['build']}" if r["solver"] == "claude-sd" else DISPLAY.get(r["solver"], r["solver"])
series = {}
for r in data:
    if r["metric"] != "throughput" or not r.get("ms_step"): continue
    k = lab(r)
    if k not in SERIES: continue
    series.setdefault(k, []).append((r["cells"], r["ms_step"]/EVALS.get(r["integrator"], 1)))

fig, ax = plt.subplots(figsize=(sty.SINGLE_COL * 1.7 * _FIG_SCALE, sty.SINGLE_COL * 1.15 * _FIG_SCALE))
ax.axvspan(1.296e5, 2.007e5, color="0.88", zorder=0)
ax.text(1.6e5, 30, "crossover\n130$-$200 K cells", fontsize=10.5, color="0.4",
        ha="center", style="italic")

order = ["CS cuFFT_f32", "MuMax-CO", "mumax3", "CS VkFFT_f32", "mumax+", "CS cuFFT_f64"]
line_handles = {}
for k in order:
    if k not in series: continue
    pts = sorted(series[k]); xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    s = SERIES[k]
    ln, = ax.loglog(xs, ys, marker=s["marker"], ls=s["ls"], color=s["color"], label=s["label"],
                     mec="white", mew=0.5)
    line_handles[k] = ln

_v = {k: dict(series[k]) for k in series}
_r3 = _v["mumax3"][10000] / _v["CS cuFFT_f32"][10000]
_rp = _v["mumax+"][10000] / _v["CS cuFFT_f32"][10000]
ax.annotate(f"{_r3:.1f}$\\times$ vs mumax3\n{_rp:.0f}$\\times$ vs mumax$^+$",
            xy=(1e4, _v["CS cuFFT_f32"][10000]),
            xytext=(1.6e5, 0.062), fontsize=10.5, ha="left",
            arrowprops=dict(arrowstyle="->", color="0.4", lw=0.8))

ax.set_xlabel("cell count"); ax.set_ylabel("ms / field evaluation")
ax.grid(True, which="major", ls="-", lw=0.4, color="0.85", zorder=1)
ax.grid(True, which="minor", ls=":", lw=0.3, color="0.9", zorder=1)
# Legend grouped by code family: all Claude-SD entries first, then all mumax-family entries.
legend_order = ["CS cuFFT_f32", "CS VkFFT_f32", "CS cuFFT_f64", "mumax3", "MuMax-CO", "mumax+"]
leg_handles = [line_handles[k] for k in legend_order if k in line_handles]
leg_labels = [SERIES[k]["label"] for k in legend_order if k in line_handles]
ax.legend(leg_handles, leg_labels, loc="upper left")
sty.panel_label(ax, "a"); ax.texts[-1].set_fontsize(13.5)
fig.tight_layout()
sty.savefig(fig, "Fig3a_throughput")

# ============ Fig 3b — per-scenario grouped bars (ms/eval, Table 2) ==========
scen = ["SP#4 2-D\n10 K", "pow-2 3-D\n65 K", "medium 3-D\n540 K", "large 3-D\n2.5 M"]
_cells = [10000, 65536, 540000, 2500000]   # canonical S2, S1, S3, S5 grids
bars = {k: [_v[k][c] for c in _cells]
        for k in ["CS cuFFT_f32", "CS VkFFT_f32", "mumax3", "MuMax-CO", "mumax+"]}
order2 = ["CS cuFFT_f32", "CS VkFFT_f32", "mumax3", "MuMax-CO", "mumax+"]
fig2, ax2 = plt.subplots(figsize=(sty.SINGLE_COL * 1.8 * _FIG_SCALE, sty.SINGLE_COL * 1.1 * _FIG_SCALE))
x = np.arange(len(scen)); w = 0.16
bar_handles = {}
for i, k in enumerate(order2):
    b = ax2.bar(x + (i - 2) * w, bars[k], w, label=SERIES[k]["label"], color=SERIES[k]["color"],
                edgecolor="white", linewidth=0.4, zorder=3)
    bar_handles[k] = b
allvals = np.array([bars[k] for k in order2])
for j in range(len(scen)):
    imin = allvals[:, j].argmin()
    ax2.text(x[j] + (imin - 2) * w, allvals[imin, j] * 0.78, "*", ha="center", va="top",
             color="black", fontsize=12, fontweight="bold")
ax2.set_yscale("log")
ax2.set_ylim(0.02, None)   # keep the fastest-bar asterisk of the 10 K group inside the axes
ax2.set_xticks(x); ax2.set_xticklabels(scen)
ax2.set_ylabel("ms / field evaluation (log)")
ax2.grid(True, axis="y", which="major", ls="-", lw=0.4, color="0.85", zorder=0)
# Two-column legend grouped by code family (Claude-SD | mumax family), padded
# with an invisible spacer so column-major fill splits cleanly by family.
cs_keys = [k for k in order2 if k.startswith("CS")]
mumax_keys = [k for k in order2 if not k.startswith("CS")]
ncol_rows = max(len(cs_keys), len(mumax_keys))
blank = plt.Rectangle((0, 0), 0, 0, alpha=0)
leg_handles, leg_labels = [], []
for group in (cs_keys, mumax_keys):
    for i in range(ncol_rows):
        if i < len(group):
            leg_handles.append(bar_handles[group[i]]); leg_labels.append(SERIES[group[i]]["label"])
        else:
            leg_handles.append(blank); leg_labels.append("")
ax2.legend(leg_handles, leg_labels, ncol=2, loc="upper left")
sty.panel_label(ax2, "b"); ax2.texts[-1].set_fontsize(13.5)
fig2.tight_layout()
sty.savefig(fig2, "Fig3b_scenario_bars")
