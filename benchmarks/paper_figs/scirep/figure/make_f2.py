# NOTE: copied from benchmarks/ for the paper folder (global rule: figures+scripts co-located).
# Canonical pipeline: benchmarks/paper_figs/ + benchmarks/make_report.py (regenerates from all_solvers.json).
"""F2 — µMAG standard-problem validation panel (SP#1, SP#2, SP#4, SP#5),
Claude-SD. SP#3 was removed (2026-08): the thin-film hysteresis loop
previously shown here was not the literal SP#3 cube energy-crossing
protocol, and a literature check found the real SP#3 ground-state
structure has three competing states (flower/twisted-flower/vortex, with
transitions at L_c=8.16 and 8.47) that a simple flower-vs-vortex
comparison does not resolve; see paper/case_studies/sp3_investigation.md."""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import npj_style as sty
sty.apply()
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[4]  # repo root (copied to benchmarks/paper_figs/scirep/figure)
NB = ROOT / "notebooks"
BM = ROOT / "benchmarks"
OUT = pathlib.Path(__file__).parent
CS = sty.SOLVER["csd_f64"]

fig = plt.figure(figsize=(sty.DOUBLE_COL, sty.DOUBLE_COL * 0.58))
gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.9)

# (a) SP#1 — L_c energy crossing
ax = fig.add_subplot(gs[0, 0:2])
# 2026-11-27: was notebooks/46_results.json (Ms = 860 kA/m, L_c = 99.7 nm), which
# disagreed with the showcase (Ms = 800 kA/m, L_c = 115.7 nm). Both panels now
# read the single matched-protocol data file (muMAG SP#1 permalloy Ms = 800 kA/m).
d = json.loads((pathlib.Path(__file__).resolve().parents[1] / "showcase" / "figure" / "sp1_crosscheck.json").read_text())
L = np.array(d["protocol"]["L_nm"], dtype=float)
_p = d["claude_sd"]["Ms800"]["minimize"]["points"]
Es = np.array([_p[f"S_L{int(l)}"]["E_aJ"] for l in L])
Ev = np.array([_p[f"vortex_L{int(l)}"]["E_aJ"] for l in L])
ax.plot(L, Es, "o-", color=CS["color"], ms=3.5, label="S-state")
ax.plot(L, Ev, "s-", color="#56B4E9", ms=3.5, label="vortex")
sgn = np.sign(Es - Ev); idx = np.where(np.diff(sgn) != 0)[0]
if len(idx):
    i = idx[0]; Lc = L[i] + (L[i+1]-L[i])*(Es-Ev)[i]/((Es-Ev)[i]-(Es-Ev)[i+1])
    ax.axvline(Lc, color="0.4", ls=":", lw=1.0)
    ax.text(Lc, ax.get_ylim()[1]*0.92, f"$L_c$={Lc:.0f} nm", fontsize=7)
ax.set_xlabel(r"$L$ (nm)"); ax.set_ylabel(r"$E$ (aJ)")
ax.legend(loc="best"); sty.auto_minor(ax)
sty.panel_label(ax, "a")

# (b) SP#2 — remanence vs d/lex
ax = fig.add_subplot(gs[0, 2:4])
sp2 = np.loadtxt(BM / "sp2" / "sp2_remanence_double.csv", delimiter=",", skiprows=1)
ax.semilogx(sp2[:, 0], sp2[:, 1], "o-", color=sty.COMPONENT["mx"], ms=3.5, label=r"$\langle m_x\rangle$")
ax.semilogx(sp2[:, 0], sp2[:, 2], "s-", color=sty.COMPONENT["my"], ms=3.5, label=r"$\langle m_y\rangle$")
ax.set_xlabel(r"$d/\ell_\mathrm{ex}$"); ax.set_ylabel(r"remanent $\langle m\rangle/M_s$")
ax.legend(loc="best")
sty.panel_label(ax, "b")

# (c) SP#4 — <m>(t)
ax = fig.add_subplot(gs[1, 0:2])
t4 = np.loadtxt(BM / "sp4_trajectory_cs.csv", delimiter=",", skiprows=1)
ax.plot(t4[:, 0], t4[:, 1], color=sty.COMPONENT["mx"], label=r"$\langle m_x\rangle$")
ax.plot(t4[:, 0], t4[:, 2], color=sty.COMPONENT["my"], label=r"$\langle m_y\rangle$")
ax.plot(t4[:, 0], t4[:, 3], color=sty.COMPONENT["mz"], label=r"$\langle m_z\rangle$")
_r = json.loads((BM / "sp4_200x50" / "mumag_sp4_field1_submissions.json").read_text())["summary"]["mx_range_all"]
ax.axhspan(_r[0], _r[1], color="0.55", lw=0, alpha=0.5, label=r"$\mu$MAG submissions, 1 ns")
ax.set_xlabel(r"$t$ (ns)"); ax.set_ylabel(r"$\langle m\rangle$")
ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.14)); sty.auto_minor(ax)
sty.panel_label(ax, "c")

# (d) SP#5 — vortex-core trajectory
ax = fig.add_subplot(gs[1, 2:4])
sp5 = np.loadtxt(BM / "sp5" / "core_double.txt")
ax.plot(sp5[:, 1], sp5[:, 2], "-", lw=1.0, color=CS["color"])
ax.plot(sp5[0, 1], sp5[0, 2], "o", color="#009E73", label="start")
ax.plot(sp5[-1, 1], sp5[-1, 2], "s", color="#D55E00", label=r"$t=8$ ns")
ax.set_xlabel(r"$x_c$ (nm)"); ax.set_ylabel(r"$y_c$ (nm)")
ax.legend(loc="best"); ax.set_aspect("equal", "datalim")
sty.panel_label(ax, "d")

fig.tight_layout()
sty.savefig(fig, "Fig2_umag_validation")
