"""SP#1-type vortex-nucleation critical size: Claude-SD vs mumax3 under ONE
matched protocol. Reads sp1_crosscheck.json (written by sp1_crosscheck.py:
identical mumax3-generated seeds loaded into both codes, Ms/Aex/alpha/
geometry/mesh matched, exchange + demag only). Replaces the earlier
hand-typed Claude-SD arrays (from apps/sp1_phase.cpp, never saved to a data
file). Produces sp1_phase_diagram.png; sp1_states.png (domain maps) is made
by make_sp1_states.py."""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 18, "axes.labelsize": 18,
                      "xtick.labelsize": 16.2, "ytick.labelsize": 16.2})

HERE = pathlib.Path(__file__).parent
DATA = json.loads((HERE / "sp1_crosscheck.json").read_text())

MS_TAG = "Ms800"        # muMAG SP#1 permalloy Ms = 800 kA/m (paper text)
SOLVER = "minimize"     # mumax3 minimize() (Barzilai-Borwein)
CS_SOLVER = "minimize_bb_gpu"   # Claude-SD MinimizeBBGPU: the same algorithm (v1.3.0)
L = np.array(DATA["protocol"]["L_nm"], dtype=float)


def branch(code, seed, ms=MS_TAG, solver=SOLVER):
    p = DATA[code][ms][solver]["points"]
    return np.array([p[f"{seed}_L{int(l)}"]["E_aJ"] for l in L])


def crossing(L, Eu, Ev):
    dE = Ev - Eu
    idx = np.where(np.diff(np.sign(dE)))[0][0]
    frac = -dE[idx] / (dE[idx + 1] - dE[idx])
    return L[idx] + frac * (L[idx + 1] - L[idx])


Eu_cs = branch("claude_sd", "S", solver=CS_SOLVER)
Ev_cs = branch("claude_sd", "vortex", solver=CS_SOLVER)
Eu_mx, Ev_mx = branch("mumax3", "S"), branch("mumax3", "vortex")
Lc_cs = crossing(L, Eu_cs, Ev_cs)
Lc_mx = crossing(L, Eu_mx, Ev_mx)
print(f"[{MS_TAG}/{SOLVER}] L_c: Claude-SD {Lc_cs:.1f} nm, mumax3 {Lc_mx:.1f} nm")
for k, v in DATA["Lc_summary_nm"].items():
    print(f"   {k:30s} L_c = {v:.2f} nm")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.94, 6.63),
                                gridspec_kw={"width_ratios": [1.3, 1.0]})
ax1.plot(L, Eu_cs, "o-", color="steelblue", label="Claude-SD, S-state")
ax1.plot(L, Ev_cs, "s-", color="darkorange", label="Claude-SD, vortex")
ax1.plot(L, Eu_mx, "o--", color="0.35", mfc="none", label="mumax3, S-state")
ax1.plot(L, Ev_mx, "s--", color="0.35", mfc="none", label="mumax3, vortex")
ax1.axvline(Lc_cs, color="steelblue", ls=":", lw=1, alpha=0.7)
ax1.axvline(Lc_mx, color="0.35", ls=":", lw=1, alpha=0.7)
ax1.set_xlabel(r"$L$ (nm)"); ax1.set_ylabel(r"$E$ (aJ)")
ax1.text(0.97, 0.05, rf"$L_c$: Claude-SD {Lc_cs:.1f} nm" "\n" rf"mumax3 {Lc_mx:.1f} nm",
         transform=ax1.transAxes, fontsize=16.2, ha="right", va="bottom")
ax1.legend(fontsize=14.4)
ax1.grid(alpha=0.25)
ax1.text(-0.11, 1.05, "(a)", transform=ax1.transAxes, fontsize=23.4, fontweight="bold")

pct_u = (Eu_cs - Eu_mx) / Eu_mx * 100
pct_v = (Ev_cs - Ev_mx) / Ev_mx * 100
ax2.plot(L, pct_u, "o-", color="steelblue", label="S-state")
ax2.plot(L, pct_v, "s-", color="darkorange", label="vortex")
ax2.axhline(0, color="0.5", lw=0.8)
ax2.set_xlabel(r"$L$ (nm)")
ax2.set_ylabel(r"$(E_\mathrm{Claude-SD}-E_\mathrm{mx3})/E_\mathrm{mx3}$ (%)")
ax2.legend(fontsize=15.3)
ax2.grid(alpha=0.25)
ax2.text(-0.14, 1.05, "(b)", transform=ax2.transAxes, fontsize=23.4, fontweight="bold")
print(f"diff range: S-state {pct_u.min():+.3f}..{pct_u.max():+.3f}%, "
      f"vortex {pct_v.min():+.3f}..{pct_v.max():+.3f}%")

fig.tight_layout()
fig.savefig(HERE / "sp1_phase_diagram.png", dpi=150, bbox_inches="tight")
print("wrote sp1_phase_diagram.png")
