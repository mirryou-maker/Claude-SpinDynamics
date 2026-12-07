"""Item 4: why is the NB32 'T=0 threshold' (0.244e12) ~1.6x the analytic
macrospin J_c0 (~0.155e12)?

Measures the deterministic (T=0) switching time t_sw(J) from a 2%-tilted
uniform state (the notebooks/32 protocol) with BatchedLLGGPU + demag, for

  mesh 1  : one 80x80x1.5 nm cell (macrospin with the exact Newell box demag)
  mesh 16 : 5 nm cells,  mesh 32 : 2.5 nm cells, mesh 64 : 1.25 nm cells

t_sw = first time <m_z> < -0.5 (checked every `chunk` seconds). From t_sw(J)
the 'switching current within a window t_w' follows for every t_w <= t_max,
and the long-window limit gives the true instability current.

Usage: python run_jc0.py <build_python_dir> <src_root> <mesh> <dt> <t_max_ns> [chunk_ns]
Writes out/jc0/tsw_n<mesh>_dt<dt>.json
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prov as P_  # noqa: E402

build, src = Path(sys.argv[1]), Path(sys.argv[2])
mm = P_.import_micromag(build)
n = int(sys.argv[3]); dt = float(sys.argv[4]); t_max = float(sys.argv[5]) * 1e-9
chunk = float(sys.argv[6]) * 1e-9 if len(sys.argv) > 6 else 0.05e-9

Ms, A, Ku, alpha, Pol = 1.0e6, 1.5e-11, 1.0e6, 0.02, 0.5
L, tz = 80e-9, 1.5e-9
OUT = HERE / "out" / "jc0"; OUT.mkdir(parents=True, exist_ok=True)
rec_path = OUT / f"tsw_n{n}_dt{dt:.3e}.json"
if rec_path.exists():
    print("exists", rec_path.name); sys.exit(0)


def cfg():
    c = mm.BatchedLLGConfig()
    c.Ms, c.alpha, c.A, c.K1 = Ms, alpha, A, Ku
    c.easy = mm.Vec3(0, 0, 1); c.p = mm.Vec3(0, 0, 1)
    c.d_free, c.P, c.Lambda, c.beta = tz, Pol, 1.0, 0.0
    return c


# J grid: dense near the analytic macrospin threshold, coarser above
J = np.unique(np.round(np.concatenate([
    np.arange(0.140, 0.180, 0.0025), np.arange(0.180, 0.400, 0.005)]), 5)) * 1e12
R = len(J)
grid = mm.StructuredGrid(n, n, 1, L / n, L / n, tz)
meta = P_.prov(mm, src, build)
b = mm.BatchedLLGGPU(R, grid, cfg(), dt, seed=1); b.enable_demag()
b.set_J(list(map(float, J))); b.set_T([0.0] * R)
b.set_uniform(0.02, 0.0, float(np.sqrt(1 - 0.02 ** 2)))
nchunk = max(1, int(round(chunk / dt)))
tsw = np.full(R, np.nan)
t, t0 = 0.0, time.time()
mz_trace = []
while t < t_max - 1e-18:
    b.run(nchunk); t += nchunk * dt
    mz = np.array(b.get_avg_m()).reshape(R, 3)[:, 2]
    new = np.isnan(tsw) & (mz < -0.5)
    tsw[new] = t
    if len(mz_trace) < 4000:
        mz_trace.append([t] + mz.tolist())
    if not np.isnan(tsw).any():
        break
rec = dict(kind="T0_switching_time", mesh=n, dxy=L / n, dt=dt, t_max=t_max,
           chunk=nchunk * dt, seed=1, T=0.0, tilt_mx=0.02, J=J.tolist(),
           t_sw=[None if np.isnan(x) else float(x) for x in tsw],
           mz_trace=mz_trace, wall_s=time.time() - t0,
           params=dict(Ms=Ms, A=A, Ku=Ku, alpha=alpha, P=Pol, Lambda=1.0, beta=0.0,
                       d_free=tz, L=L, demag=True, gilbert_form=True),
           provenance=meta)
P_.dump(rec_path, rec)
print(f"[tsw n={n} dt={dt:.2e} t_max={t_max*1e9:g}ns] {time.time()-t0:.0f}s")
for j, ts in zip(J, tsw):
    print(f"  J={j/1e12:.4f}e12  t_sw={'-' if np.isnan(ts) else f'{ts*1e9:.3f} ns'}")
