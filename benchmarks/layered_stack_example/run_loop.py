"""Free-layer easy-axis loop + stray field for one discretization of the pMTJ pillar.

usage: py -3.13 run_loop.py <kind L|F|C> <out_dir> [--dm 1e-6] [--tilt 1.0] [--step 10] [--tol 0.05]

Protocol (identical for every grid):
  1. Relax at H = 0 from uniform +z (free up, reference up = P state), BB minimizer
     (mm.minimize_bb, CPU float64), stop when max|dm| over 10 steps <= --dm.
  2. Record the stray field of the reference layer on the free layer for that relaxed state
     (demag with free-layer Ms set to 0, thickness-weighted average over free-layer disk cells).
  3. Descending branch: H = 0, -step, -2 step, ... (mT, applied at --tilt deg from +z toward +x),
     each point relaxed from the previous state, until the state leaves the branch (free <mz> <= 0.5,
     or reference <mz> < 0.99; see left_branch). Then bisection between the
     last unswitched state and the first switched field until the bracket is <= --tol mT.
     H_sw- = bracket midpoint.
  4. Ascending branch from the relaxed AP state (free down) at H = 0, same procedure -> H_sw+.
  5. offset = (H_sw+ + H_sw-)/2, coercive half-width = (H_sw+ - H_sw-)/2.
Wall time of the whole procedure (steps 1-4) is reported, plus per-relaxation step counts.
"""
import argparse
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lstack import MU0, Model, mm, np, FREE, REF, D_PILLAR, DX  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("kind")
ap.add_argument("out")
ap.add_argument("--dm", type=float, default=1e-6)
ap.add_argument("--tilt", type=float, default=1.0)
ap.add_argument("--step", type=float, default=10.0)
ap.add_argument("--tol", type=float, default=0.05)
ap.add_argument("--dx", type=float, default=DX * 1e9)
ap.add_argument("--tag", default="")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
T_MT = 1e-3 / MU0          # A/m per mT

t_all = time.perf_counter()
M = Model(a.kind, dx=a.dx * 1e-9)
t_build = time.perf_counter() - t_all
nsteps = []


def copy(m):
    v = mm.VectorField3D(M.grid)
    mm.from_numpy(v, mm.to_numpy(m))
    return v


def relax_at(m, H_mT):
    M.set_field(H_mT * T_MT, a.tilt)
    r = M.relax(m, stop_max_dm=a.dm)
    nsteps.append(int(r.steps))
    if not r.converged:
        print(f"  WARNING not converged at {H_mT} mT (steps {r.steps})", flush=True)
    return r


def left_branch(mf, mref_z, sign):
    """True when the relaxed state is no longer on the initial (unswitched) branch.
    Unswitched states have |<mz_free>| ~ 0.95 and <mz_ref> ~ 1. A plain sign test is not
    enough: a BB relaxation through a switching event can stall in a half-reversed
    multi-domain state (seen with <mz_free> ~ +0.01 and the reference layer split into
    domains), which a sign test would accept as unswitched and reuse as the next start."""
    return (-sign * mf[2] <= 0.5) or (mref_z < 0.99)


def branch(m0, sign):
    """sign=-1: descending from free up; +1: ascending from free down."""
    loop = []
    m = copy(m0)
    H_ok, m_ok = 0.0, copy(m0)
    H = 0.0
    while True:
        H += sign * a.step
        if abs(H) > 3000:
            raise RuntimeError("no switching up to 3 T")
        relax_at(m, H)
        mf = M.m_free(m)
        mr = M.m_ref(m)[2]
        loop.append((H, *mf, mr))
        if left_branch(mf, mr, sign):
            H_bad = H
            break
        H_ok, m_ok = H, copy(m)
    while abs(H_bad - H_ok) > a.tol:
        Hm = 0.5 * (H_ok + H_bad)
        m = copy(m_ok)
        relax_at(m, Hm)
        mf = M.m_free(m)
        mr = M.m_ref(m)[2]
        loop.append((Hm, *mf, mr))
        if left_branch(mf, mr, sign):
            H_bad = Hm
        else:
            H_ok, m_ok = Hm, m
    mref_min = min(r[4] for r in loop if -sign * r[3] > 0.5 and r[4] >= 0.99)   # accepted states
    n_bad = sum(1 for r in loop if r[4] < 0.99)   # post-switch states with a split reference layer
    return 0.5 * (H_ok + H_bad), abs(H_bad - H_ok), sorted(loop), mref_min, n_bad


res = dict(kind=a.kind, nz=M.nz, dz_nm=[round(float(t) * 1e9, 4) for t in M.dz],
           cells_total=M.ncells, cells_magnetic=int(M.disk.sum()) * int(len(M.free_k) + len(M.ref_k)),
           nx=M.n, dx_nm=a.dx, diameter_nm=D_PILLAR * 1e9, free=FREE, ref=REF,
           stop_max_dm=a.dm, tilt_deg=a.tilt, coarse_step_mT=a.step, bisect_tol_mT=a.tol,
           omp_num_threads=os.environ.get("OMP_NUM_THREADS"), cpu=platform.processor(),
           micromag_version=getattr(mm, "__version__", "?"))

# 1-2: remanent P and AP states, stray field
out = {}
for state, up in (("P", True), ("AP", False)):
    m = M.m_init(free_up=up, ref_up=True)
    relax_at(m, 0.0)
    Hs = M.stray_from_ref(m)
    Hd_tot = mm.VectorField3D(M.grid); Hd_tot.set_uniform(mm.Vec3(0, 0, 0))
    M.demag.accumulate(m, M.mat, Hd_tot)
    arr = mm.to_numpy(m)
    out[state] = dict(m=m,
                      stray_avg_mT=(M.layer_avg(Hs, M.free_k) / T_MT).tolist(),
                      demag_tot_free_avg_mT=(M.layer_avg(mm.to_numpy(Hd_tot), M.free_k) / T_MT).tolist(),
                      m_free=M.m_free(m).tolist(), m_ref=M.m_ref(m).tolist())
    np.save(os.path.join(a.out, f"{a.kind}{a.tag}_stray_map_{state}.npy"), M.layer_map(Hs, M.free_k) / T_MT)
    np.save(os.path.join(a.out, f"{a.kind}{a.tag}_mfree_map_{state}.npy"), M.layer_map(arr, M.free_k))
    # through-thickness non-uniformity of m in the free layer (only resolvable on F)
    fk = M.free_k
    res[f"free_mz_spread_over_sublayers_{state}"] = float(
        np.max(np.abs(arr[fk, ..., 2] - arr[fk, ..., 2].mean(axis=0))[:, M.disk]))
res["remanence"] = {k: {kk: vv for kk, vv in v.items() if kk != "m"} for k, v in out.items()}

# 3-4: branches
t0 = time.perf_counter()
Hm_, brm, loop_d, mref_d, nbd = branch(out["P"]["m"], -1)
print(f"{a.kind}: H_sw- = {Hm_:.3f} mT (bracket {brm:.3f})", flush=True)
Hp_, brp, loop_a, mref_a, nba = branch(out["AP"]["m"], +1)
print(f"{a.kind}: H_sw+ = {Hp_:.3f} mT (bracket {brp:.3f})", flush=True)
res.update(H_sw_minus_mT=Hm_, H_sw_plus_mT=Hp_, bracket_minus_mT=brm, bracket_plus_mT=brp,
           offset_mT=0.5 * (Hp_ + Hm_), half_width_mT=0.5 * (Hp_ - Hm_),
           ref_mz_min_accepted_states=float(min(mref_d, mref_a)),
           n_switched_states_with_split_ref=int(nbd + nba),
           wall_build_s=t_build, wall_loop_s=time.perf_counter() - t0,
           wall_total_s=time.perf_counter() - t_all,
           relaxations=len(nsteps), bb_steps_total=int(sum(nsteps)), bb_steps_max=int(max(nsteps)))
tag = f"{a.kind}{a.tag}"
with open(os.path.join(a.out, f"loop_{tag}.csv"), "w") as f:
    f.write("branch,H_mT,mx_free,my_free,mz_free,mz_ref\n")
    for b, L in (("down", loop_d), ("up", loop_a)):
        for r in L:
            f.write(f"{b},{r[0]:.4f},{r[1]:.6f},{r[2]:.6f},{r[3]:.6f},{r[4]:.7f}\n")
json.dump(res, open(os.path.join(a.out, f"result_{tag}.json"), "w"), indent=1)
print(json.dumps({k: res[k] for k in ("kind", "cells_total", "H_sw_minus_mT", "H_sw_plus_mT", "offset_mT",
                                      "wall_total_s", "bb_steps_total")}), flush=True)
