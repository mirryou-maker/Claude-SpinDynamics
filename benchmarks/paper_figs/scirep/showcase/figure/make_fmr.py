# Thin-film FMR (NB13 part B, refined): 20-ns record -> 0.05 GHz resolution,
# Claude-SD vs a matched mumax3 run (paper/showcase/figure/_mx3_fmr/) on the
# identical 80x80x4 nm Py island, plus an explicit agreement/difference panel.
import sys, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from micromag_locate import add_micromag_to_path
add_micromag_to_path()
import micromag as mm

plt.rcParams.update({"font.size": 18, "axes.labelsize": 18,
                      "xtick.labelsize": 16.2, "ytick.labelsize": 16.2})

mu_0 = 4e-7 * np.pi
gamma0 = 1.76e11

nx = ny = 20; dx = 4e-9
g = mm.StructuredGrid(nx, ny, 1, dx, dx, dx)
mat = mm.Material.permalloy()

m = mm.uniform_mag(g, mm.Vec3(1, 0, 0))
B_bias = 20e-3
H_bias = B_bias / mu_0
H0 = H_bias * 0.002
f_max = 50e9

zee = mm.ZeemanField(mm.Vec3(H_bias, 0, 0))
heff = mm.EffectiveFieldSum()
heff.add(zee); heff.add(mm.DemagField(g))  # 80x80x4 nm island (open BC)
heff.add(mm.ExchangeField(mm.BoundaryCondition.Neumann))

dt = 5e-13
t_total = 20e-9                      # 20 ns -> df = 0.05 GHz
n = int(t_total / dt)
integ = mm.RK4Integrator(dt)
mz_rec = np.empty(n + 1)
t = 0.0
for k in range(n + 1):
    mz_rec[k] = mm.mean_magnetization(m)[2]
    pulse = mm.sinc_pulse(t, mm.Vec3(0, 0, H0), f_max)
    zee.H_ext = mm.Vec3(H_bias, 0, pulse.z)
    integ.step(m, mat, heff)
    t += dt

freqs = np.fft.rfftfreq(n + 1, d=dt)
spec = np.abs(np.fft.rfft(mz_rec - mz_rec.mean()))**2
i_pk = np.argmax(spec[1:]) + 1
f_pk = freqs[i_pk]
# in-plane film Kittel: f = (gamma mu0 / 2pi) sqrt(H (H + Ms))
f_kittel = gamma0 * mu_0 / (2 * np.pi) * np.sqrt(H_bias * (H_bias + mat.Ms))
print(f"CS peak {f_pk/1e9:.3f} GHz   Kittel(in-plane) {f_kittel/1e9:.3f} GHz")

# --- matched mumax3 run on the identical geometry/material (see
# _mx3_fmr/fmr_thinfilm.mx3): 1 ps broadband transverse kick then a 20 ns
# free ring-down recorded at the same 0.5 ps cadence.
mx3_table = HERE / "_mx3_fmr" / "fmr_thinfilm.out" / "table.txt"
mx3_data = np.loadtxt(mx3_table, skiprows=1)
t_mx3 = mx3_data[:, 0] - mx3_data[0, 0]
mz_mx3 = mx3_data[:, 3]
dt_mx3 = t_mx3[1] - t_mx3[0]
freqs_mx3 = np.fft.rfftfreq(len(mz_mx3), d=dt_mx3)
spec_mx3 = np.abs(np.fft.rfft(mz_mx3 - mz_mx3.mean()))**2
band_mx3 = (freqs_mx3 > 1e9) & (freqs_mx3 < 12e9)
i_pk_mx3 = np.argmax(spec_mx3 * band_mx3)
f_pk_mx3 = freqs_mx3[i_pk_mx3]
pct_diff = abs(f_pk - f_pk_mx3) / f_pk_mx3 * 100
print(f"mumax3 peak {f_pk_mx3/1e9:.3f} GHz   CS-vs-mumax3 diff {pct_diff:.2f}%")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24.05, 6.63),
                                    gridspec_kw={"width_ratios": [1.15, 1.15, 0.8]})
tt = np.arange(n + 1) * dt * 1e9
ax1.plot(tt[:8000], mz_rec[:8000], lw=0.8, color="C0", label="Claude-SD")
ax1.plot(t_mx3[:8000] * 1e9, mz_mx3[:8000], lw=0.8, color="C3", ls="--", label="mumax3")
ax1.set_xlabel(r"$t$ (ns)")
ax1.set_ylabel(r"$\langle m_z\rangle$")
ax1.legend(fontsize=15.3)
ax1.text(-0.12, 1.05, "(a)", transform=ax1.transAxes, fontsize=23.4, fontweight="bold")

band = (freqs > 1e9) & (freqs < 12e9)
ax2.semilogy(freqs[band] / 1e9, spec[band] / spec[band].max(), "-", lw=1.0,
             color="C0", marker="o", ms=2.2, label="Claude-SD")
ax2.semilogy(freqs_mx3[band_mx3] / 1e9, spec_mx3[band_mx3] / spec_mx3[band_mx3].max(),
             "--", lw=1.0, color="C3", marker="s", ms=2.2, label="mumax3")
ax2.axvline(f_pk / 1e9, color="C0", ls=":", lw=1.1)
ax2.axvline(f_pk_mx3 / 1e9, color="C3", ls=":", lw=1.1)
ax2.axvline(f_kittel / 1e9, color="k", ls=":", lw=1.2,
            label=rf"infinite-film Kittel: {f_kittel/1e9:.2f} GHz")
ax2.set_xlabel(r"$f$ (GHz)")
ax2.set_ylabel(r"power $|\widetilde{m}_z|^2$ (normalized)")
ax2.legend(fontsize=14.4)
ax2.grid(alpha=0.3, which="both")
ax2.text(-0.12, 1.05, "(b)", transform=ax2.transAxes, fontsize=23.4, fontweight="bold")

# --- agreement / difference panel (symbol plot, not bars) ------------------
labels = ["Claude-SD", "mumax3", "Kittel\n(infinite film)"]
vals = [f_pk / 1e9, f_pk_mx3 / 1e9, f_kittel / 1e9]
colors = ["C0", "C3", "0.4"]
markers = ["o", "^", "D"]
xs = np.arange(len(labels))
for x, v, c, mk in zip(xs, vals, colors, markers):
    ax3.plot(x, v, marker=mk, ms=11, color=c, mec="white", mew=0.8, ls="none", zorder=3)
    ax3.text(x, v + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=14.4)
ax3.set_xlim(-0.5, len(labels) - 0.5)
ax3.set_ylim(top=vals[2] * 1.18)
ax3.set_xticks(xs); ax3.set_xticklabels(labels, fontsize=13.5)
ax3.set_ylabel(r"$f_\mathrm{res}$ (GHz)")
ax3.grid(alpha=0.25, axis="y")
ax3.text(-0.18, 1.05, "(c)", transform=ax3.transAxes, fontsize=23.4, fontweight="bold")

fig.tight_layout()
fig.savefig(HERE / "fmr_thinfilm_refined.png", dpi=200, bbox_inches="tight")
print("wrote fmr_thinfilm_refined.png")
