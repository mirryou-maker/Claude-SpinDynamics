"""SP#2 figure -- remanence components + coercivity vs d/lex (Claude-SD f64),
with mumax3 (same grids / protocol) and the small-particle limit.

Data (2026-11-27; the previous version hand-typed three coercivity values
from an unconverged run):
  sp2_remanence_double.csv     Claude-SD remanence (run_sp2_claude_sd.py)
  sp2_coercivity_double.csv    Claude-SD fine-step Hc (SP2_MODE=coercivity)
  sp2_mumax3_coercivity.csv    mumax3 fine-step Hc (sp2_crosssolver.py --coercivity)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.loadtxt(os.path.join(HERE, "sp2_remanence_double.csv"), delimiter=",", skiprows=1)
dlex, mx, my, mz = d[:, 0], d[:, 1], d[:, 2], d[:, 3]


def load(name):
    p = os.path.join(HERE, name)
    return np.atleast_2d(np.loadtxt(p, delimiter=",", skiprows=1)) if os.path.exists(p) else None


hc_cs, hc_mx = load("sp2_coercivity_double.csv"), load("sp2_mumax3_coercivity.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))

ax1.semilogx(dlex, mx, "o-", label=r"$\langle m_x\rangle/M_s$ (long axis)")
ax1.semilogx(dlex, my, "s-", label=r"$\langle m_y\rangle/M_s$")
ax1.semilogx(dlex, mz, "^-", label=r"$\langle m_z\rangle/M_s$ (thin axis)")
ax1.set_xlabel(r"$d/\ell_{ex}$"); ax1.set_ylabel(r"remanent $\langle m\rangle/M_s$")
ax1.set_title("SP#2 remanence after [111] saturation (Claude-SD f64)")
ax1.grid(True, which="both", ls=":", alpha=0.4); ax1.legend(fontsize=9)

if hc_cs is not None:
    ax2.errorbar(hc_cs[:, 0], hc_cs[:, 1], yerr=hc_cs[:, 2], fmt="d-", color="#d62728",
                 capsize=2, label="Claude-SD")
if hc_mx is not None:
    ax2.errorbar(hc_mx[:, 0], hc_mx[:, 1], yerr=hc_mx[:, 2], fmt="o", mfc="none", color="k",
                 ms=8, capsize=2, label="mumax3")
ax2.axhline(0.05707, color="0.5", ls=":", label="small-particle limit 0.0571")
ax2.set_xscale("log")
ax2.set_xlabel(r"$d/\ell_{ex}$"); ax2.set_ylabel(r"coercive field $|H_c|/M_s$")
ax2.set_title(r"SP#2 coercivity along [111] ($\Delta H = 0.002\,M_s$)")
ax2.grid(True, which="both", ls=":", alpha=0.4); ax2.legend(fontsize=9)

fig.tight_layout()
out = os.path.join(HERE, "fig_sp2.png")
fig.savefig(out, dpi=150)
print("wrote", out)
