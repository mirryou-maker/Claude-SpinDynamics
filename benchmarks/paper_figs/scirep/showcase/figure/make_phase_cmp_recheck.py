# Supplementary Fig. S8: skyrmion D-K phase diagram, Claude-SD vs mumax3, both
# seeded with the same mumax3 NeelSkyrmion(1,-1) state (OVF), from the data of
# the 2026-12-06 recheck at a24ab7f:
#   (a,b) full LLG, alpha=0.05, 30 ns: Claude-SD RK45IntegratorGPU vs mumax3 Run()
#         benchmarks/recheck_72ab9b3/phase_dyn/phase_dyn_summary_a24ab7f.json
#   (c,d) energy minimization: Claude-SD MinimizeBBGPU vs mumax3 Minimize(),
#         the same Barzilai-Borwein algorithm at the same default stop
#         benchmarks/basin_audit/phase_bb_v130_mx3seed_f64.json (CS, float64;
#         _f32.json = float32 build, reported in the stats file)
#         benchmarks/basin_audit/mumax3_minimize_phase_cache_20260725.json (mx_min)
# Writes phase_cmp_dyn.png (name kept; included by supplementary.tex) and
# phase_cmp_recheck_stats.json with the agreement counts quoted in the SI.
import pathlib, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[4]
B = ROOT / "benchmarks"
A = 15e-12
D_values = np.linspace(0.5e-3, 5.0e-3, 8)
K_values = np.linspace(0.2e6, 1.2e6, 8)

dyn = json.loads((B / "recheck_72ab9b3/phase_dyn/phase_dyn_summary_a24ab7f.json").read_text())
Q_cs_dyn, Q_mx_dyn = np.array(dyn["cs"]), np.array(dyn["mx"])
def _q(path, kind):
    d = json.loads(path.read_text()); Q = np.full((8, 8), np.nan)
    for r in d[kind]["rows"]:
        Q[r["ik"], r["jd"]] = r["Q"]
    return d, Q


st, Q_cs_min = _q(B / "basin_audit/phase_bb_v130_mx3seed_f64.json", "bb")
_, Q_cs_min32 = _q(B / "basin_audit/phase_bb_v130_mx3seed_f32.json", "bb")
old, Q_cs_relax = _q(B / "basin_audit/phase_a24ab7f_mx3seed_f64.json", "relax")
Q_mx_min = np.array(json.loads((B / "basin_audit/mumax3_minimize_phase_cache_20260725.json").read_text())["mx_min"])


def phase_of(Q):
    a = np.abs(Q)
    return np.where(a >= 0.7, 2, np.where(a >= 0.3, 1, 0))


def stats(a, b):
    pa, pb = phase_of(a), phase_of(b)
    return {"class_agree": int((pa == pb).sum()), "absdQ_lt_0.05": int((np.abs(a - b) < 0.05).sum()),
            "n": int(a.size), "median_absdQ": float(np.median(np.abs(a - b)))}


S = {"dynamics_alpha0.05_30ns": stats(Q_cs_dyn, Q_mx_dyn),
     "minimize_bb_f64": stats(Q_cs_min, Q_mx_min),
     "minimize_bb_f32": stats(Q_cs_min32, Q_mx_min),
     "bb_f32_vs_bb_f64": stats(Q_cs_min32, Q_cs_min),
     "relaxgpu_vs_mumax3_minimize": stats(Q_cs_relax, Q_mx_min),
     "repo_head_cs": [dyn.get("repo_head"), st.get("repo_head"), old.get("repo_head")]}
(HERE / "phase_cmp_recheck_stats.json").write_text(json.dumps(S, indent=1))

plt.rcParams.update({"font.size": 12, "axes.labelsize": 12,
                     "xtick.labelsize": 10.8, "ytick.labelsize": 10.8})
cmap = ListedColormap(["#c6dbef", "#fdd49e", "#a1d99b"])
norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
fig, axes = plt.subplots(2, 2, figsize=(13.8, 11.0), sharex=True, sharey=True)
dD = (D_values[-1] - D_values[0]) / 7
dK = (K_values[-1] - K_values[0]) / 7
ext = [(D_values[0] - dD/2)*1e3, (D_values[-1] + dD/2)*1e3,
       (K_values[0] - dK/2)*1e-6, (K_values[-1] + dK/2)*1e-6]
panels = [(axes[0, 0], Q_cs_dyn, "(a)", "Claude-SD, LLG $\\alpha=0.05$, 30 ns"),
          (axes[0, 1], Q_mx_dyn, "(b)", "mumax3, LLG $\\alpha=0.05$, 30 ns"),
          (axes[1, 0], Q_cs_min, "(c)", "Claude-SD, MinimizeBBGPU"),
          (axes[1, 1], Q_mx_min, "(d)", "mumax3, Minimize()")]
for ax, Q, lab, title in panels:
    ax.imshow(phase_of(Q), origin="lower", aspect="auto", extent=ext, cmap=cmap, norm=norm)
    for ik, K in enumerate(K_values):
        for jd, D in enumerate(D_values):
            ax.text(D*1e3, K*1e-6, f"{Q[ik, jd]:+.2f}", ha="center", va="center", fontsize=8)
    Kx = np.linspace(K_values[0], K_values[-1], 200)
    ax.plot(4*np.sqrt(A*Kx)/np.pi*1e3, Kx*1e-6, "k--", lw=1.4)
    ax.set_xlim(ext[0], ext[1])
    ax.set_title(title, fontsize=11)
    ax.text(-0.1, 1.04, lab, transform=ax.transAxes, fontsize=15.6, fontweight="bold")
for ax in axes[1]:
    ax.set_xlabel(r"$D$ (mJ m$^{-2}$)")
for ax in axes[:, 0]:
    ax.set_ylabel(r"$K_u$ (MJ m$^{-3}$)")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.legend(handles=[Patch(fc="#c6dbef", label="uniform"),
                    Patch(fc="#fdd49e", label="stripe/partial"),
                    Patch(fc="#a1d99b", label="skyrmion"),
                    plt.Line2D([], [], color="k", ls="--", label=r"$D_c=4\sqrt{AK_u}/\pi$")],
           fontsize=10.8, loc="lower center", ncol=4, frameon=False)
fig.savefig(HERE / "phase_cmp_dyn.png", dpi=200, bbox_inches="tight")
print(json.dumps(S, indent=1))
