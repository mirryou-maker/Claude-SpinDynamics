"""SP#1 domain-state maps (S-state vs vortex, L=120 nm) -- Claude-SD only
(same quick relax as notebooks/02_sp1_phase_diagram.py Part 3), restyled
for the main-paper showcase: no panel titles (info in the caption),
continues the (a)/(b) labeling of sp1_phase_diagram.png as (c)/(d), and
text sized for main-paper reproduction (+20% vs the original showcase
draft)."""
import sys, pathlib, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 18, "axes.labelsize": 18,
                      "xtick.labelsize": 16.2, "ytick.labelsize": 16.2})

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from micromag_locate import add_micromag_to_path
add_micromag_to_path()
import micromag as mm


def relax_to_energy(grid, mat, use_vortex, t_max=3e-9):
    m = mm.VectorField3D(grid)
    if use_vortex:
        cx = grid.nx * grid.dx / 2
        cy = grid.ny * grid.dy / 2
        m.set_vortex(cx, cy, 5e-9)
    else:
        m.set_uniform(mm.Vec3(1.0, 0.05, 0.0))
    m.normalize()
    heff = mm.EffectiveFieldSum()
    heff.add(mm.ExchangeField())
    heff.add(mm.DemagField(grid))
    integ = mm.RK45Integrator()
    t = 0.0
    while t < t_max:
        dt = integ.step(m, mat, heff)
        t += dt
    E = heff.total_energy(m, mat)
    return E, mm.to_numpy(m)


L_nm = 120
d = 5e-9
n_cell = int(round(L_nm * 1e-9 / d))
nz = 2
grid = mm.StructuredGrid(n_cell, n_cell, nz, d, d, d)
mat = mm.Material.permalloy(); mat.alpha = 0.5

t0 = time.perf_counter()
E_u, m_u = relax_to_energy(grid, mat, use_vortex=False)
E_v, m_v = relax_to_energy(grid, mat, use_vortex=True)
print(f"S-state E={E_u*1e18:.3f} aJ, vortex E={E_v*1e18:.3f} aJ, wall={time.perf_counter()-t0:.1f}s")

fig, axes = plt.subplots(1, 2, figsize=(14.95, 6.63))
labels = ["(c)", "(d)"]
Es = [E_u, E_v]
for ax, arr, lab, E in zip(axes, (m_u, m_v), labels, Es):
    mx_ = arr[0, :, :, 0]
    my_ = arr[0, :, :, 1]
    s = 2
    X = np.arange(n_cell) * d * 1e9
    Y = np.arange(n_cell) * d * 1e9
    im = ax.imshow(mx_, origin="lower", cmap="RdBu_r",
                    extent=[0, X[-1], 0, Y[-1]], vmin=-1, vmax=1)
    ax.quiver(X[::s], Y[::s], mx_[::s, ::s], my_[::s, ::s],
              scale=15, width=0.006, color="k", alpha=0.6)
    ax.set_xlabel(r"$x$ (nm)"); ax.set_ylabel(r"$y$ (nm)")
    ax.text(0.03, 0.03, rf"$E={E*1e18:.2f}$ aJ", transform=ax.transAxes,
            fontsize=16.2, color="white",
            bbox=dict(fc="black", alpha=0.55, ec="none", pad=2))
    cbar = plt.colorbar(im, ax=ax, label=r"$m_x$")
    cbar.ax.tick_params(labelsize=16.2)
    ax.text(-0.13, 1.05, lab, transform=ax.transAxes, fontsize=23.4, fontweight="bold")

fig.tight_layout()
fig.savefig(HERE / "sp1_states.png", dpi=150, bbox_inches="tight")
print("wrote sp1_states.png")
