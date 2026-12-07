"""Fig. 6a run (copy of stt_regen_20261201/run_fp.py): identical physics, grids, N, seeds and dt
to benchmarks/stt_fp/run_stt_fp_compare.py; only the module import and the
provenance block differ.  Usage: python run_fp.py <build_python_dir> <src_root>
Writes out/stt_fp_compare.json (same schema + "provenance").
"""
import os, sys, json, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prov as P_
BUILD, SRC = Path(sys.argv[1]), Path(sys.argv[2])
mm = P_.import_micromag(BUILD)
META = P_.prov(mm, SRC, BUILD)
sys.path.insert(0, str(SRC / "benchmarks" / "stt_fp"))
from fp_axial import macrospin_params, psw_fp
T_START = time.time()

Ms, K, alpha, P, d, V, T, t_win = 580e3, 0.5e6, 0.02, 0.5, 10e-9, 1e-24, 300.0, 2e-9
pp = macrospin_params(Ms, K, alpha, V, T, P, d)
Jc0, Delta, tau_N = pp["Jc0"], pp["Delta"], pp["tau_N"]
print(f"micromag {getattr(mm, '__version__', '?')}  CUDA={mm.cuda_available()}")
print(f"Delta={Delta:.2f}  tau_N={tau_N:.3e} s  Jc0_analytic={Jc0:.4e} A/m2")


def cfg():
    c = mm.BatchedMacrospinConfig()
    c.Ms, c.alpha, c.V, c.K1 = Ms, alpha, V, K
    c.easy = mm.Vec3(0, 0, 1); c.p = mm.Vec3(0, 0, 1)
    c.d_free, c.P, c.Lambda, c.beta = d, P, 1.0, 0.0
    return c


def run_batch(J_list, T_val, dt, t_end, seed, state=None):
    R = len(J_list)
    b = mm.BatchedMacrospinGPU(R, cfg(), dt, seed=seed)
    b.set_J(list(map(float, J_list))); b.set_T([float(T_val)] * R)
    if state is not None:
        b.set_state(list(np.asarray(state, float).reshape(-1)))
    b.run(int(round(t_end / dt)))
    return np.array(b.get_mz())


out = dict(params=dict(Ms=Ms, K=K, alpha=alpha, P=P, Lambda=1.0, d=d, V=V, T=T, t_window=t_win),
           Delta=Delta, tau_N=tau_N, Jc0_analytic=Jc0)

# --- 1. T=0 instability threshold from the simulation (2% tilt, 100 ns) --------
ig = np.round(np.arange(0.990, 1.0301, 0.002), 4)
tilt = np.tile([0.02, 0.0, np.sqrt(1 - 0.02**2)], (len(ig), 1))
mz0 = run_batch(ig * Jc0, 0.0, 1e-13, 100e-9, seed=1, state=tilt)
sw = np.where(mz0 < -0.5)[0]
i_c_sim = float(ig[sw[0]]) if len(sw) else float("nan")
# below threshold the tilt must relax back (mz -> 1); check the last non-switching point
print(f"T=0: first switching i = {i_c_sim}  (mz at i={ig[0]}: {mz0[0]:.4f})")
out["T0_threshold"] = dict(i_grid=ig.tolist(), mz_100ns=mz0.tolist(), i_first_switch=i_c_sim)

# --- 2. P_sw(i) at 300 K: simulation, N trials per point ----------------------
i_grid = np.round(np.arange(0.80, 1.3001, 0.02), 4)
N = 2000
t0 = time.time()
mz = run_batch(np.repeat(i_grid * Jc0, N), T, 1e-13, t_win, seed=2024).reshape(len(i_grid), N)
P_sim = (mz < -0.5).mean(axis=1)
print(f"sim dt=1e-13: {len(i_grid)*N} replicas in {time.time()-t0:.1f}s")

# dt-convergence subset
i_sub = np.array([0.90, 0.96, 1.00, 1.06, 1.14])
mz2 = run_batch(np.repeat(i_sub * Jc0, N), T, 2e-14, t_win, seed=777).reshape(len(i_sub), N)
P_sim_dt = (mz2 < -0.5).mean(axis=1)

# --- 3. Fokker-Planck reference ------------------------------------------------
t0 = time.time()
P_fp = np.array([psw_fp(i, Delta, tau_N, t_win) for i in i_grid])
P_fp_fine = np.array([psw_fp(i, Delta, tau_N, t_win, N=16000,
                             dt=0.5e-3 * tau_N / Delta) for i in i_sub])
P_fp_sub = np.array([psw_fp(i, Delta, tau_N, t_win) for i in i_sub])
print(f"FP done in {time.time()-t0:.1f}s; max |coarse-fine| on subset = "
      f"{np.max(np.abs(P_fp_sub - P_fp_fine)):.2e}")

# --- 4. agreement --------------------------------------------------------------
sig = np.sqrt(np.maximum(P_fp * (1 - P_fp), 1e-12) / N)
z = (P_sim - P_fp) / np.maximum(sig, 1.0 / N)
chi2 = float(np.sum(z**2))


def i_half(i, p):
    k = np.where(np.diff(np.sign(p - 0.5)) != 0)[0][0]
    return float(i[k] + (0.5 - p[k]) * (i[k + 1] - i[k]) / (p[k + 1] - p[k]))


ifine = np.linspace(0.80, 1.30, 501)
Pfp_dense = np.array([psw_fp(i, Delta, tau_N, t_win, N=4000) for i in ifine[::10]])
print(f"{'i':>6} {'P_sim':>7} {'P_fp':>7} {'z':>6}")
for a, b_, c, zz in zip(i_grid, P_sim, P_fp, z):
    print(f"{a:6.3f} {b_:7.4f} {c:7.4f} {zz:6.2f}")
print(f"chi2 = {chi2:.1f} for {len(i_grid)} points;  i(P=0.5): sim={i_half(i_grid,P_sim):.4f}"
      f"  FP={i_half(i_grid,P_fp):.4f}")
for a, b_, c in zip(i_sub, P_sim_dt, P_fp_fine):
    print(f"dt=2e-14  i={a:.2f}  P_sim={b_:.4f}  P_fp(fine)={c:.4f}")

out.update(N=N, i=i_grid.tolist(), P_sim=P_sim.tolist(), P_fp=P_fp.tolist(), z=z.tolist(),
           chi2=chi2, dof=len(i_grid),
           i_half_sim=i_half(i_grid, P_sim), i_half_fp=i_half(i_grid, P_fp),
           dt_check=dict(i=i_sub.tolist(), dt=2e-14, P_sim=P_sim_dt.tolist(),
                         P_fp_fine=P_fp_fine.tolist(), P_fp_coarse=P_fp_sub.tolist()),
           fp_dense=dict(i=ifine[::10].tolist(), P=Pfp_dense.tolist()),
           micromag_version=getattr(mm, "__version__", "?"),
           seeds=dict(T0=1, sweep=2024, dt_check=777),
           dt=dict(T0=1e-13, sweep=1e-13, dt_check=2e-14), T0_window=100e-9,
           wall_s=time.time() - T_START, provenance=META)
OUTD = HERE / "out" / (os.environ.get("CSD_DIAG_VARIANT") and f"diag_{os.environ['CSD_DIAG_VARIANT']}" or "")
OUTD.mkdir(parents=True, exist_ok=True)
(OUTD / "stt_fp_compare.json").write_text(json.dumps(out, indent=1))
print("wrote stt_fp_compare.json")
