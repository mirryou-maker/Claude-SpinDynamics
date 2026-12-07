# Combine the per-K-row partials (phase_dyn_part_<ik>.json) into the full
# dynamics-matched (alpha=0.05) D-K phase diagram and plot it:
#   Claude-SD RK45IntegratorGPU (full LLG, alpha=0.05)  vs  mumax3 Run() (alpha=0.05)
import pathlib, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

HERE = pathlib.Path(__file__).resolve().parent
A = 15e-12
D_values = np.linspace(0.5e-3, 5.0e-3, 8)
K_values = np.linspace(0.2e6, 1.2e6, 8)
nK, nD = len(K_values), len(D_values)

Q_cs = np.full((nK, nD), np.nan)
Q_mx = np.full((nK, nD), np.nan)
alpha = None
missing = []
for ik in range(nK):
    p = HERE / f"phase_dyn_part_{ik}.json"
    if not p.exists():
        missing.append(ik); continue
    d = json.loads(p.read_text())
    Q_cs[ik] = d["cs"]; Q_mx[ik] = d["mx"]; alpha = d.get("alpha", alpha)
if missing:
    print("WARNING missing rows:", missing)

# persist combined cache
(HERE / "phase_cmp_dyn_cache.json").write_text(json.dumps(
    {"cs_relax_a05": Q_cs.tolist(), "mx_llg_a05": Q_mx.tolist(), "alpha": alpha}))


def phase_of(Q):
    a = np.abs(Q)
    return np.where(a >= 0.7, 2, np.where(a >= 0.3, 1, 0))


valid = ~(np.isnan(Q_cs) | np.isnan(Q_mx))
agree = 100.0 * np.mean(phase_of(Q_cs)[valid] == phase_of(Q_mx)[valid]) if valid.any() else float("nan")
plt.rcParams.update({"font.size": 12, "axes.labelsize": 12,
                      "xtick.labelsize": 10.8, "ytick.labelsize": 10.8})
cmap = ListedColormap(["#c6dbef", "#fdd49e", "#a1d99b"])
norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8), sharey=True)
# imshow's extent must be padded by half a cell so pixel CENTERS land exactly
# on D_values/K_values (where the Q labels are drawn) -- otherwise the grid
# is shifted by half a cell relative to the text and an empty half-cell
# margin appears past the last real column (D>5 mJ/m^2).
dD = (D_values[-1] - D_values[0]) / (nD - 1)
dK = (K_values[-1] - K_values[0]) / (nK - 1)
ext = [(D_values[0] - dD/2)*1e3, (D_values[-1] + dD/2)*1e3,
       (K_values[0] - dK/2)*1e-6, (K_values[-1] + dK/2)*1e-6]
a_str = f"{alpha:g}" if alpha is not None else "0.05"
for ax, Q, lab in [(axes[0], Q_cs, "(a)"), (axes[1], Q_mx, "(b)")]:
    ax.imshow(phase_of(Q), origin="lower", aspect="auto", extent=ext, cmap=cmap, norm=norm)
    for ik, K in enumerate(K_values):
        for jd, D in enumerate(D_values):
            v = Q[ik, jd]
            ax.text(D*1e3, K*1e-6, "n/a" if np.isnan(v) else f"{v:+.1f}",
                    ha="center", va="center", fontsize=7.2)
    Kx = np.linspace(K_values[0], K_values[-1], 200)
    ax.plot(4*np.sqrt(A*Kx)/np.pi*1e3, Kx*1e-6, "k--", lw=1.4,
            label=r"$D_c = 4\sqrt{AK}/\pi$")
    ax.set_xlabel(r"$D$ (mJ m$^{-2}$)")
    ax.set_xlim(ext[0], ext[1])  # exactly the color-map extent, no dead margin
    ax.legend(fontsize=9.6, loc="upper left")
    ax.text(-0.1, 1.05, lab, transform=ax.transAxes,
            fontsize=15.6, fontweight="bold")
axes[0].set_ylabel(r"$K_u$ (MJ m$^{-3}$)")
axes[1].legend(handles=[Patch(fc="#c6dbef", label="uniform"),
                        Patch(fc="#fdd49e", label="stripe/partial"),
                        Patch(fc="#a1d99b", label="skyrmion"),
                        plt.Line2D([], [], color="k", ls="--", label=r"$D_c=4\sqrt{AK}/\pi$")],
               fontsize=9.6, loc="upper left")
fig.tight_layout()
fig.savefig(HERE / "phase_cmp_dyn.png", dpi=200, bbox_inches="tight")
print(f"wrote phase_cmp_dyn.png  (agreement {agree:.1f}%, missing rows {missing})")
