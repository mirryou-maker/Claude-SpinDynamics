"""Paper figure: mesh-convergence of MTJ switching P_sw(J) (NB32/32b/32c).
Reads mtj_mesh_cache.json (dense sweep produced by notebooks/32b) -> two panels:
absolute J and own-Jc0-normalised. No GPU / no recompute. Saves directly to
paper/figure/FigS10_mesh_convergence.{pdf,png} (main.tex source of truth)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent
PAPER_FIG = HERE.parent.parent / "figure"
sys.path.insert(0, str(PAPER_FIG))
import npj_style as sty
sty.apply()
import numpy as np
import matplotlib.pyplot as plt
# This figure (main-text Fig. 12) is set +150% vs the standard npj_style
# sizing used elsewhere in the paper, per an explicit request for this
# figure only -- override locally rather than touching npj_style.py.
plt.rcParams.update({
    "font.size": 10.5, "axes.labelsize": 12, "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5, "legend.fontsize": 10.5,
})
_FIG_SCALE = 1.5

# Data: fdd90d9 build, 256 trials/point,
# dt = 5e-14 s (dx/2.5 nm)^2 capped at 2e-13 s; copy of
# benchmarks/batched_finite_T/mtj_mesh_cache_regen.json (analyze_mesh.py).
# "Jc0" there is the T=0 switching current within a 3 ns window from a 2% tilt.
data = json.loads((HERE / "mtj_mesh_cache_rngfix.json").read_text())
mu0, Ms, A = 4e-7*np.pi, 1.0e6, 1.5e-11
l_ex = np.sqrt(2*A/(mu0*Ms**2))
MESHES = [8, 16, 32, 64]
MESH_COLOR = {8: "#0072B2", 16: "#E69F00", 32: "#009E73", 64: "#D55E00"}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(sty.DOUBLE_COL * _FIG_SCALE, sty.DOUBLE_COL * 0.4 * _FIG_SCALE))
for n in MESHES:
    r = data[str(n)]
    J = np.array(r["J"]); Psw = np.array(r["P"]); N = r["N"]; err = np.sqrt(Psw*(1-Psw)/N)
    lab = f'{n}$\\times${n} ({r["dxy"]*1e9:.2f} nm)'
    a1.errorbar(J/1e12, Psw, yerr=err, fmt="o-", color=MESH_COLOR[n], ms=3.5, capsize=2, label=lab)
    a2.errorbar(J/r["Jc0"], Psw, yerr=err, fmt="o-", color=MESH_COLOR[n], ms=3.5, capsize=2,
                label=rf'{n}$\times${n}: {r["Jc0"]/1e12:.3f}')
for ax in (a1, a2):
    ax.axhline(0.5, color="0.6", ls=":", lw=0.6)
    ax.axhline(1.0, color="black", ls=":", lw=0.6, alpha=0.6)
    ax.set_ylabel(r"$P_\mathrm{sw}$")
    ax.set_ylim(-0.05, 1.08)
    sty.auto_minor(ax)
a1.set_xlabel(r"$J$ (10$^{12}$ A/m$^2$)")
a1.legend(title="mesh (cell)", loc="lower right")
sty.panel_label(a1, "a"); a1.texts[-1].set_fontsize(13.5)
a2.set_xlabel(r"$J/J_{3\,\mathrm{ns}}^\mathrm{own}$")
a2.axvline(1.0, color="#D55E00", ls="--", lw=0.8, alpha=0.6)
a2.legend(loc="lower right", title=r"$J_{3\,\mathrm{ns}}^\mathrm{own}$ (10$^{12}$ A/m$^2$)")
sty.panel_label(a2, "b"); a2.texts[-1].set_fontsize(13.5)
fig.tight_layout()
sty.savefig(fig, "FigS10_mesh_convergence")
print(f"l_ex={l_ex*1e9:.2f} nm")
