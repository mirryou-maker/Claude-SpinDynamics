# NOTE: copied from benchmarks/ for the paper folder (global rule: figures+scripts co-located).
# Canonical pipeline: benchmarks/paper_figs/ + benchmarks/make_report.py (regenerates from all_solvers.json).
"""F5 — solver capability matrix (standalone; throughput lives in F3)."""
import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import npj_style as sty
sty.apply()
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

OUT = pathlib.Path(__file__).parent
CAP_NONE, CAP_PART, CAP_FULL = "#eef2f7", "#56B4E9", "#0072B2"   # single-hue ordinal (blue)

solvers = ["Claude-SD", "mumax3", "MuMax-CO", "mumax+", "magnum.np", "OOMMF"]
feats = ["no GPU\nneeded", "float64", "float32", "cuFFT", "VkFFT", "native\nSOT", "DMI",
         "RKKY", "magneto-\nelastic", "per-cell", "auto-\nintegr.", "Python", "mx3"]
# 1 = native, 0.5 = partial (only via region-wise scripting, emulation through
# another term, or a contributed extension), 0 = none.  Checked 2026-12-07
# against mumax3 3.11.1 (binary API: B1/B2/exx.. B_mel, ext_InterExchange),
# mumax+ 1.2.1 (python package: per-cell numpy parameters, inter_exchange,
# B1/B2, Slonczewski fixed_layer) and the OOMMF 1.2b0 tree in D:/oommf (Oxs_TwoSurfaceExchange,
# scalar-field objects; DMI and spin-torque variants in app/oxs/contrib).
M = np.array([
    [1,1,1,1,1,1,1,1,1,1,1,1,1],          # Claude-SD
    [0,0,1,1,0,0.5,1,0.5,1,0.5,0,0,1],    # mumax3: SOT via Slonczewski; RKKY via ext_InterExchange; ME native; params per region
    [0,0,1,1,0,0.5,1,0.5,1,0.5,0,0,1],    # MuMax-CO (= mumax3)
    [0,1,1,1,0,0.5,1,0.5,1,1,0,1,0],      # mumax+ (f64 at runtime: MUMAXPLUS_FP_PRECISION); per-cell numpy params; RKKY via inter_exchange
    [1,1,1,1,0,1,1,1,1,1,0,1,0],          # magnum.np (PyTorch CPU/GPU, dtype; torch.fft=cuFFT on NVIDIA)
    [1,1,0,0,0,0.5,0.5,1,0,1,0,0.5,0],    # OOMMF: RKKY = Oxs_TwoSurfaceExchange; per-cell scalar fields; DMI/SOT via contrib; Python via Ubermag
], dtype=float)

fig, ax = plt.subplots(figsize=(sty.DOUBLE_COL, sty.DOUBLE_COL * 0.40))
cmap = ListedColormap([CAP_NONE, CAP_PART, CAP_FULL])
norm = BoundaryNorm([-0.25, 0.25, 0.75, 1.25], cmap.N)
ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
ax.set_xticks(np.arange(-.5, len(feats), 1), minor=True)
ax.set_yticks(np.arange(-.5, len(solvers), 1), minor=True)
ax.grid(which="minor", color="white", linewidth=2.0)
ax.tick_params(which="minor", length=0)
ax.set_xticks(range(len(feats))); ax.set_xticklabels(feats, rotation=45, ha="right", fontsize=7)
ax.set_yticks(range(len(solvers)))
ax.set_yticklabels(solvers, fontsize=8, fontweight="bold")
for i in range(len(solvers)):
    for j in range(len(feats)):
        v = M[i, j]
        if v == 1:
            ax.text(j, i, "+", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        elif v == 0.5:
            ax.text(j, i, "o", ha="center", va="center", color="0.3", fontsize=8)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
ax.legend(handles=[Patch(fc=CAP_FULL, label="full"),
                   Patch(fc=CAP_PART, label="partial"),
                   Patch(fc=CAP_NONE, ec="0.8", label="none")],
          loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3)

fig.tight_layout()
sty.savefig(fig, "FigS9_capability")
