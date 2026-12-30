# Store the FMR and spin-wave-dispersion peak frequencies behind SI Figs. S6/S7
# (main L314-317; SI "Ferromagnetic resonance of a confined island" and
# "Exchange spin-wave dispersion").
#
# The SI figures are paper/showcase/figure/fmr_thinfilm_refined.png and
# dispersion_cmp.png, produced by paper/showcase/figure/make_fmr.py and
# make_dispersion.py (identical physics to the copies in this folder; only the
# ROOT depth and mumax3 path differ). Those scripts compute the Claude-SD side
# live and never store it. This script repeats the Claude-SD computation with
# the identical code path and parameters, reads the STORED mumax3 outputs
# (no mumax3 rerun), and writes fmr_dispersion_peaks.json (+ the CS time
# series as .npy so the numbers can be re-derived without a rerun).
import sys, json, pathlib, datetime, subprocess
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from micromag_locate import add_micromag_to_path
moddir = add_micromag_to_path()
import micromag as mm

PAPER_FIG = ROOT / "paper" / "showcase" / "figure"
mu_0 = 4e-7 * np.pi
gamma0 = 1.76e11
out = {"generated": datetime.datetime.now().isoformat(timespec="seconds"),
       "repo_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                     capture_output=True, text=True).stdout.strip(),
       "micromag_module": str(moddir)}

# ---------------------------------------------------------------- FMR (S6)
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
heff.add(zee); heff.add(mm.DemagField(g))
heff.add(mm.ExchangeField(mm.BoundaryCondition.Neumann))
dt = 5e-13
t_total = 20e-9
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
np.save(HERE / "fmr_cs_mz_timeseries.npy", mz_rec)
freqs = np.fft.rfftfreq(n + 1, d=dt)
spec = np.abs(np.fft.rfft(mz_rec - mz_rec.mean()))**2
i_pk = int(np.argmax(spec[1:]) + 1)
f_pk = float(freqs[i_pk])
f_kittel = float(gamma0 * mu_0 / (2 * np.pi) * np.sqrt(H_bias * (H_bias + mat.Ms)))

fmr_mx = {}
for label, tab in [("paper_showcase", PAPER_FIG / "_mx3_fmr" / "fmr_thinfilm.out" / "table.txt"),
                   ("benchmarks_copy", HERE / "_mx3_fmr" / "fmr_thinfilm.out" / "table.txt")]:
    d = np.loadtxt(tab, skiprows=1)
    tm = d[:, 0] - d[0, 0]
    mz = d[:, 3]
    dtm = tm[1] - tm[0]
    fm = np.fft.rfftfreq(len(mz), d=dtm)
    sm = np.abs(np.fft.rfft(mz - mz.mean()))**2
    band = (fm > 1e9) & (fm < 12e9)
    j = int(np.argmax(sm * band))
    fmr_mx[label] = {"table": str(tab.relative_to(ROOT)), "n_samples": int(len(mz)),
                     "dt_s": float(dtm), "df_Hz": float(fm[1] - fm[0]),
                     "peak_bin": j, "peak_Hz": float(fm[j])}
mxp = fmr_mx["paper_showcase"]
df_cs = float(freqs[1] - freqs[0])
out["fmr"] = {
    "geometry": "20x20x1 cells, 4 nm, Py (Material.permalloy), B_bias=20 mT along x",
    "cs": {"n_samples": int(n + 1), "dt_s": dt, "df_Hz": df_cs, "peak_bin": i_pk,
           "peak_Hz": f_pk, "integrator": "CPU RK4Integrator dt=0.5 ps, sinc pulse",
           "timeseries_file": "fmr_cs_mz_timeseries.npy"},
    "mumax3": fmr_mx,
    "mumax3_version_of_paper_showcase_run": "3.11.1 (ee077035), from paper/showcase/figure/_mx3_fmr/fmr_thinfilm.out/log.txt",
    "kittel_infinite_film_Hz": f_kittel,
    "cs_minus_mumax3_Hz": f_pk - mxp["peak_Hz"],
    "cs_minus_mumax3_bins": (f_pk - mxp["peak_Hz"]) / df_cs,
    "same_bin": bool(abs(f_pk - mxp["peak_Hz"]) < 0.5 * df_cs),
}
print(f"FMR: CS {f_pk/1e9:.4f} GHz (bin {i_pk}), mumax3 {mxp['peak_Hz']/1e9:.4f} GHz "
      f"(bin {mxp['peak_bin']}), df {df_cs/1e9:.4f} GHz, Kittel {f_kittel/1e9:.3f} GHz")

# ---------------------------------------------------------- dispersion (S7)
nx, dx = 200, 20e-9
B_bias = 0.1
H_bias = B_bias / mu_0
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


def read_mx3(outdir):
    ovfs = sorted(outdir.glob("m*.ovf"))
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


def ridge(k, f, S):
    fpos = np.where(f > 0)[0]
    fs, ks = [], []
    for i in np.where(k > 0)[0]:
        col = S[fpos, i]
        j = int(np.argmax(col))
        if col[j] > 5 * np.median(col):
            ks.append(k[i]); fs.append(f[fpos[j]])
    o = np.argsort(ks)
    return np.array(ks)[o], np.array(fs)[o]


def fd(kk):
    return gamma0 / (2 * np.pi) * (B_bias + D_sw * (4 / dx**2) * np.sin(kk * dx / 2)**2)


def cont(kk):
    return gamma0 / (2 * np.pi) * (B_bias + D_sw * kk**2)


cs_xt = run_cs()
np.save(HERE / "disp_cs_my_xt.npy", cs_xt)
mx_dir = PAPER_FIG / "_mx3_disp" / "disp.out"
mx_xt = read_mx3(mx_dir)
k, f, S_cs = mm.field_fft2d(cs_xt, dt=dt_save, dx=dx)
k2, f2, S_mx = mm.field_fft2d(mx_xt, dt=dt_save, dx=dx)
df = float(np.min(np.diff(np.unique(np.abs(f)))))
df_mx = float(np.min(np.diff(np.unique(np.abs(f2)))))
kc, fc = ridge(k, f, S_cs)
km, fm = ridge(k2, f2, S_mx)


def stats(kk, ff, df):
    r = ff - fd(kk)
    return {"n_k": int(len(kk)), "max_abs_dev_from_FD_Hz": float(np.max(np.abs(r))),
            "max_abs_dev_from_FD_bins": float(np.max(np.abs(r)) / df),
            "n_within_one_bin": int(np.sum(np.abs(r) <= df)),
            "n_within_half_bin": int(np.sum(np.abs(r) <= 0.5 * df))}


common = sorted(set(np.round(kc, 3)) & set(np.round(km, 3)))
dcm = [float(fc[np.argmin(abs(kc - c))] - fm[np.argmin(abs(km - c))]) for c in common]
out["dispersion"] = {
    "chain": "200x1x1 cells, dx=20 nm, Py, exchange+Zeeman (B=0.1 T along x), demag off",
    "record": "2 ns, frames every 10 ps", "df_Hz": df,
    "mumax3_source": str(mx_dir.relative_to(ROOT)) + " (mumax3 3.12, 6e5c98bb, from its log.txt)",
    "ridge_rule": "per k>0 column, argmax over f>0, kept if > 5x column median (as make_dispersion.py)",
    "cs": {"k_rad_per_m": kc.tolist(), "f_Hz": fc.tolist(), **stats(kc, fc, df), "n_frames": int(cs_xt.shape[0]), "df_Hz": df,
           "timeseries_file": "disp_cs_my_xt.npy"},
    "mumax3": {"k_rad_per_m": km.tolist(), "f_Hz": fm.tolist(), **stats(km, fm, df_mx), "n_frames": int(mx_xt.shape[0]), "df_Hz": df_mx},
    "fd_lattice_Hz_at_cs_k": fd(kc).tolist(),
    "continuum_Hz_at_cs_k": cont(kc).tolist(),
    "cs_minus_mumax3_at_common_k": {"n_common_k": len(common),
                                    "max_abs_Hz": float(max(map(abs, dcm))) if dcm else None,
                                    "n_equal": int(sum(abs(x) < 0.5 * df for x in dcm)),
                                    "n_differ_by_one_bin": int(sum(0.5 * df <= abs(x) <= 1.2 * df for x in dcm)),
                                    "note": "the two codes' f grids differ slightly (CS 200 frames, mumax3 201 OVFs incl. t=0)"},
}
print("disp CS:", stats(kc, fc, df), " mumax3:", stats(km, fm, df_mx), " df", df, df_mx)
(HERE / "fmr_dispersion_peaks.json").write_text(json.dumps(out, indent=1))
print("wrote fmr_dispersion_peaks.json")
