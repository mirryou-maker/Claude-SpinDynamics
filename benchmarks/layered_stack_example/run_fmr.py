"""Free-layer FMR frequency at remanence (P state) by ringdown, one discretization.

usage: py -3.13 run_fmr.py <kind L|F|C> <out_dir> [--t 1.0] [--theta 3] [--rtol 1e-4] [--atol 1e-6]

Protocol (identical for every grid): relax the P state at H = 0 (BB, stop_max_dm 1e-8), rotate
the free-layer magnetization by --theta degrees about +y, then integrate the LLG with
RK45 (CPU DOPRI5, default tolerances unless given), alpha = 0.01 in both magnetic layers,
for --t ns. The thickness-weighted free-layer <mx>(t) is fitted to
A exp(-t/tau) cos(2 pi f t + phi) + c.  Reported: f, tau, number of RK45 steps, wall time.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lstack import Model, mm, np  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("kind")
ap.add_argument("out")
ap.add_argument("--t", type=float, default=1.0)
ap.add_argument("--theta", type=float, default=3.0)
ap.add_argument("--rtol", type=float, default=None)
ap.add_argument("--atol", type=float, default=None)
ap.add_argument("--tag", default="")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

t_all = time.perf_counter()
M = Model(a.kind)
m = M.m_init()
M.set_field(0.0, 0.0)
M.relax(m, stop_max_dm=1e-8)
arr = mm.to_numpy(m)
th = np.radians(a.theta)
R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
arr[M.free_k] = arr[M.free_k] @ R.T
mm.from_numpy(m, arr)
for idx in range(M.ncells):
    M.matf.alpha_field[idx] = 0.01
opts = mm.RK45Options()
if a.rtol is not None:
    opts.rtol = a.rtol
if a.atol is not None:
    opts.atol = a.atol
integ = mm.RK45Integrator(opts)
integ.set_material_field(M.matf)
t_end = a.t * 1e-9
ts, mx = [0.0], [M.m_free(m)[0]]
t = 0.0
t0 = time.perf_counter()
nst = 0
while t < t_end:
    if t + integ.dt_current > t_end:
        integ.dt_current = t_end - t
    t += integ.step(m, M.mat, M.heff)
    nst += 1
    ts.append(t)
    mx.append(M.m_free(m)[0])
wall_dyn = time.perf_counter() - t0
ts, mx = np.array(ts), np.array(mx)
# initial guess from zero crossings
tu = np.linspace(0, t_end, 4001)
xu = np.interp(tu, ts, mx) - np.interp(tu, ts, mx).mean()
zc = np.flatnonzero(np.diff(np.sign(xu)) != 0)
f0 = (len(zc) - 1) / 2 / (tu[zc[-1]] - tu[zc[0]]) if len(zc) > 2 else 10e9


def model(t, A, tau, f, ph, c):
    return A * np.exp(-t / tau) * np.cos(2 * np.pi * f * t + ph) + c


p, cov = curve_fit(model, ts, mx, p0=[mx[0] - mx[-1], 1e-9, f0, 0.0, mx[-1]], maxfev=20000)
perr = np.sqrt(np.diag(cov))
res = dict(kind=a.kind, cells_total=M.ncells, nz=M.nz, t_ns=a.t, theta_deg=a.theta,
           rtol=opts.rtol, atol=opts.atol, f_GHz=p[2] / 1e9, f_err_GHz=perr[2] / 1e9,
           tau_ns=p[1] * 1e9, rk45_steps=nst, dt_mean_s=t_end / nst,
           wall_dyn_s=wall_dyn, wall_total_s=time.perf_counter() - t_all,
           fit_rms=float(np.sqrt(np.mean((model(ts, *p) - mx) ** 2))),
           omp_num_threads=os.environ.get("OMP_NUM_THREADS"))
np.savetxt(os.path.join(a.out, f"fmr_{a.kind}{a.tag}.csv"), np.c_[ts, mx], delimiter=",",
           header="t_s,mx_free", comments="")
json.dump(res, open(os.path.join(a.out, f"fmr_{a.kind}{a.tag}.json"), "w"), indent=1)
print(json.dumps(res), flush=True)
