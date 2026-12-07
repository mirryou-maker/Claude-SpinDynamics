# Spin-wave dispersion (NB15 refined): Claude-SD vs mumax3 (identical 1-D chain,
# exchange + Zeeman only) with BOTH the continuum parabola and the exact
# finite-difference lattice dispersion overlaid. The FD curve
#   f(k) = gamma0/(2pi) [B0 + (2A/Ms)(4/dx^2) sin^2(k dx/2)]
# is what a cell-based code actually solves; at dx = 20 nm it departs from the
# continuum k^2 curve at large k, which is the "discrepancy" seen in NB15.
import sys, os, pathlib, subprocess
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

mu_0 = 4e-7 * np.pi
gamma0 = 1.76e11
nx, dx = 200, 20e-9
B_bias = 0.1
H_bias = B_bias / mu_0
mat = mm.Material.permalloy()
D_sw = 2 * mat.A_exchange / mat.Ms
dt_sim, dt_save, t_sim, f_max, H_p = 0.5e-12, 10e-12, 2e-9, 20e9, 500.0


def run_cs():
    g = mm.StructuredGrid(nx, 1, 1, dx, dx, dx)
    zee_b = mm.ZeemanField(mm.Vec3(H_bias, 0, 0))
    zee_ac = mm.ZeemanField(mm.Vec3(0, 0, 0))
    heff = mm.EffectiveFieldSum()
    heff.add(zee_b); heff.add(zee_ac)
    heff.add(mm.ExchangeField(mm.BoundaryCondition.Neumann))
    m = mm.uniform_mag(g, mm.Vec3(1, 0, 0))
    arr = mm.to_numpy(m)
    rng = np.random.default_rng(7)
    arr[..., 1] += rng.normal(0, 1e-3, arr[..., 1].shape)
    arr[..., 2] += rng.normal(0, 1e-3, arr[..., 2].shape)
    arr /= np.linalg.norm(arr, axis=-1, keepdims=True)
    mm.from_numpy(m, arr)
    integ = mm.RK4Integrator(dt_sim)
    n_frames = int(t_sim / dt_save)
    my_xt = np.zeros((n_frames, nx))
    t, frame, t_last = 0.0, 0, -dt_save
    while t < t_sim:
        zee_ac.H_ext = mm.sinc_pulse(t, mm.Vec3(0, H_p, 0), f_max)
        integ.step(m, mat, heff)
        t += dt_sim
        if t - t_last >= dt_save - 1e-15 and frame < n_frames:
            my_xt[frame, :] = mm.to_numpy(m)[0, 0, :, 1]
            frame += 1; t_last = t
    return my_xt


def run_mx3():
    """Same chain in mumax3 (demag off), m_y(x,t) from autosaved OVFs."""
    SPD = pathlib.Path(os.environ.get("MX3_TMP", str(HERE / "_mx3_disp")))
    SPD.mkdir(exist_ok=True)
    mx3exe = os.environ.get("MX3_EXE",
        "mumax3")  # set MX3_EXE to the mumax3 binary
    scr = SPD / "disp.mx3"
    scr.write_text(f"""SetGridSize({nx}, 1, 1)
SetCellSize({dx:.3e}, {dx:.3e}, {dx:.3e})
Msat = {mat.Ms}
Aex = {mat.A_exchange}
alpha = {mat.alpha}
FixDt = 1e-12
EnableDemag = false
DefRegion(1, xrange(-{dx:.1e}, {dx:.1e}))
B_ext = vector({B_bias}, 0, 0)
B_ext.setregion(1, vector({B_bias}, mu0*10*{H_p}*sinc(2*pi*{f_max}*(t-100e-12)), 0))
m = uniform(1, 0.001, 0.001)
autosave(m, {dt_save:.0e})
run({t_sim:.0e})
""")
    out = SPD / "disp.out"
    subprocess.run([mx3exe, "-o", str(out), str(scr)], capture_output=True)
    ovfs = sorted(out.glob("m*.ovf"))
    my_xt = np.zeros((len(ovfs), nx))
    for i, p in enumerate(ovfs):
        with open(p, "rb") as f:
            while True:
                line = f.readline()
                if b"Begin: Data" in line:
                    break
            np.fromfile(f, dtype="<f4", count=1)
            d = np.fromfile(f, dtype="<f4", count=3 * nx).reshape(nx, 3)
        my_xt[i, :] = d[:, 1]
    return my_xt


def spectrum(my_xt):
    k, f, S = mm.field_fft2d(my_xt, dt=dt_save, dx=dx)
    return k, f, S


def ridge(k, f, S, nf):
    """peak frequency vs k (positive quadrant) from the S(k,f) map"""
    fpos = np.where(f > 0)[0]
    fs, ks = [], []
    for i in np.where(k > 0)[0]:
        col = S[fpos, i]
        j = int(np.argmax(col))
        if col[j] > 5 * np.median(col):
            ks.append(k[i]); fs.append(f[fpos[j]])
    o = np.argsort(ks)
    return np.array(ks)[o], np.array(fs)[o]


cs_xt = run_cs()
mx_xt = run_mx3()
k, f, S_cs = spectrum(cs_xt)
_, _, S_mx = spectrum(mx_xt)
nf = cs_xt.shape[0] // 2

k_th = np.linspace(0, k.max(), 400)
f_cont = gamma0 / (2 * np.pi) * (B_bias + D_sw * k_th**2)
f_fd = gamma0 / (2 * np.pi) * (B_bias + D_sw * (4 / dx**2) * np.sin(k_th * dx / 2)**2)

plt.rcParams.update({"font.size": 18, "axes.labelsize": 18,
                      "xtick.labelsize": 16.2, "ytick.labelsize": 16.2})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19.50, 7.15))
ext = [k.min() / 1e6, k.max() / 1e6, 0, f[nf - 1] / 1e9]
Sp = S_cs[:nf, :]
ax1.imshow(np.log10(Sp + Sp[Sp > 0].min() * 1e-3), origin="lower",
           aspect="auto", extent=ext, cmap="inferno")
sel = k_th * dx / 2 < np.pi
ax1.plot(k_th / 1e6, f_cont / 1e9, "w:", lw=1.4,
         label=r"continuum: $\frac{\gamma_0}{2\pi}(B_0+\frac{2A}{M_s}k^2)$")
ax1.plot(k_th / 1e6, f_fd / 1e9, "c--", lw=1.4,
         label=r"FD lattice: $\frac{4}{\Delta x^2}\sin^2\!\frac{k\Delta x}{2}$")
ax1.set_ylim(0, 20); ax1.set_xlim(0, ext[1])
ax1.set_xlabel(r"$k$ (Mrad m$^{-1}$)")
ax1.set_ylabel(r"$f$ (GHz)")
ax1.legend(fontsize=14.4, loc="upper left")
ax1.text(-0.1, 1.05, "(a)", transform=ax1.transAxes, fontsize=23.4, fontweight="bold")

kc, fc = ridge(k, f, S_cs, nf)
km, fm = ridge(k, f, S_mx, nf)
ax2.plot(kc / 1e6, fc / 1e9, "o", ms=5, color="#1f77b4", label="Claude-SD")
ax2.plot(km / 1e6, fm / 1e9, "s", ms=4, mfc="none", color="#d62728",
         label="mumax3 (same chain)")
ax2.plot(k_th / 1e6, f_cont / 1e9, "k:", lw=1.2, label="continuum $k^2$")
ax2.plot(k_th / 1e6, f_fd / 1e9, "g--", lw=1.2, label="FD lattice")
ax2.set_xlim(0, ext[1]); ax2.set_ylim(0, 20)
ax2.set_xlabel(r"$k$ (Mrad m$^{-1}$)")
ax2.set_ylabel(r"$f$ (GHz)")
ax2.legend(fontsize=14.4)
ax2.grid(alpha=0.3)
ax2.text(-0.1, 1.05, "(b)", transform=ax2.transAxes, fontsize=23.4, fontweight="bold")

fig.tight_layout()
fig.savefig(HERE / "dispersion_cmp.png", dpi=200, bbox_inches="tight")
print("wrote dispersion_cmp.png")
