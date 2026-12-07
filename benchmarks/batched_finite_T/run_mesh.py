"""(Copy of stt_regen_20261201/run_mesh.py; diagnostic builds write to
out/diag_<tag>/mesh.)
NB32 mesh study with dt proportional to dx^2.

Same physics as notebooks/32*.py: 80x80x1.5 nm CoFeB PMA free layer,
Ms=1e6 A/m, A=1.5e-11 J/m, Ku=1e6 J/m^3, alpha=0.02, P=0.5, Lambda=1, beta=0,
p = easy = +z, BatchedLLGGPU + enable_demag (exchange + uniaxial + demag +
Slonczewski STT + thermal), start m=+z, 2 ns window at 300 K, switched <=>
<m_z>(2 ns) < -0.5.

Changes vs the manuscript runs (review M3):
  * dt rule  dt = 5e-14 s * (dx / 2.5 nm)^2, capped at 2e-13 s
      -> 10 nm: 2e-13 (cap; dx^2 would give 8e-13), 5 nm: 2e-13,
         2.5 nm: 5e-14, 1.25 nm: 1.25e-14   (5 -> 2.5 -> 1.25 nm strictly ~dx^2)
    plus dt-halving runs (--dt explicit) to measure the time-step error.
  * equal trial count per mesh (default R=256) and independent seeds per point
    (seed = 1000*mesh + 10*j_index + dt_code), each J point its own record.
  * absolute-J grid shared by all meshes: J = 0.200 ... 0.340 e12 step 0.010e12.

Modes
  python run_mesh.py <build_python_dir> <src_root> t0    <mesh> [t_ns]
  python run_mesh.py <build_python_dir> <src_root> sweep <mesh> <Jlist_e12 comma> [dt] [R]
Records: out/mesh/<mode>_n<mesh>_dt<dt>_J<J>.json (+ per-replica mz arrays).
Already-present records are skipped (ledger/resume).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prov as P_  # noqa: E402

build, src = Path(sys.argv[1]), Path(sys.argv[2])
mm = P_.import_micromag(build)
mode = sys.argv[3]
n = int(sys.argv[4])

Ms, A, Ku, alpha, Pol = 1.0e6, 1.5e-11, 1.0e6, 0.02, 0.5
L, tz = 80e-9, 1.5e-9
t_max = 2.0e-9
T_K = 300.0
J_GRID_E12 = np.round(np.arange(0.200, 0.3401, 0.010), 3)


def dt_rule(dxy):
    return min(2e-13, 5e-14 * (dxy / 2.5e-9) ** 2)


def cfg():
    c = mm.BatchedLLGConfig()
    c.Ms, c.alpha, c.A, c.K1 = Ms, alpha, A, Ku
    c.easy = mm.Vec3(0, 0, 1); c.p = mm.Vec3(0, 0, 1)
    c.d_free, c.P, c.Lambda, c.beta = tz, Pol, 1.0, 0.0
    return c


PARAMS = dict(Ms=Ms, A=A, Ku=Ku, alpha=alpha, P=Pol, Lambda=1.0, beta=0.0,
              d_free=tz, Lx=L, Ly=L, Lz=tz, p=[0, 0, 1], easy=[0, 0, 1],
              gilbert_form=True, demag="BatchedDemagGPU (Newell, open BC)",
              integrator="BatchedLLGGPU (Depondt-Mertens, Philox thermal)",
              switch_criterion="<m_z> < -0.5 at end of window")

dxy = L / n
grid = mm.StructuredGrid(n, n, 1, dxy, dxy, tz)
OUT = HERE / "out" / (f"diag_{os.environ['CSD_DIAG_VARIANT']}" if os.environ.get("CSD_DIAG_VARIANT") else "") / "mesh"
OUT.mkdir(parents=True, exist_ok=True)
# optional tag (env RUN_TAG) so a repeat of an existing (mesh, dt, J) point on
# another host -- e.g. the cross-host determinism check -- gets its own record
TAG = os.environ.get("RUN_TAG", "")
# optional seed offset (env SEED_OFFSET, default 0) for independent-seed repeats
SEED_OFFSET = int(os.environ.get("SEED_OFFSET", "0"))


def avg_mz(b, R):
    return np.array(b.get_avg_m()).reshape(R, 3)[:, 2]


if mode == "t0":
    # T=0 'switching current within t_win' from a 2%-tilted uniform state:
    # identical protocol to notebooks/32 measure_Jc0 (t_ns default 3.0), but the
    # dt rule above and a coarse grid of 0.005e12 then 41 fine points.
    t_ns = float(sys.argv[5]) if len(sys.argv) > 5 else 3.0
    dt = float(sys.argv[6]) if len(sys.argv) > 6 else dt_rule(dxy)
    rec_path = OUT / f"t0_n{n}_dt{dt:.3e}_t{t_ns:g}ns.json"
    if rec_path.exists():
        print("exists", rec_path.name); sys.exit(0)
    meta = P_.prov(mm, src, build)
    nstep = int(round(t_ns * 1e-9 / dt))

    def first_switch(Jgrid):
        R = len(Jgrid)
        b = mm.BatchedLLGGPU(R, grid, cfg(), dt, seed=1); b.enable_demag()
        b.set_J(list(map(float, Jgrid))); b.set_T([0.0] * R)
        b.set_uniform(0.02, 0.0, float(np.sqrt(1 - 0.02 ** 2)))
        b.run(nstep)
        mz = avg_mz(b, R)
        sw = np.where(mz < -0.5)[0]
        return (int(sw[0]) if len(sw) else -1), mz

    t0 = time.time()
    coarse = np.arange(0.10e12, 0.5001e12, 0.005e12)
    i, mzc = first_switch(coarse)
    fine, mzf, Jth = None, None, float("nan")
    if i > 0:
        fine = np.linspace(coarse[i - 1], coarse[i], 21)
        j, mzf = first_switch(fine)
        Jth = float(fine[j]) if j >= 0 else float(coarse[i])
    # monotonicity check: every coarse point above threshold must have switched
    nonmono = int(np.sum(mzc[i:] >= -0.5)) if i >= 0 else -1
    rec = dict(kind="T0_threshold", mesh=n, dxy=dxy, dt=dt, t_window=t_ns * 1e-9,
               n_steps=nstep, T=0.0, seed=1, tilt_mx=0.02, J_threshold=Jth,
               coarse_J=coarse.tolist(), coarse_mz=mzc.tolist(),
               fine_J=None if fine is None else fine.tolist(),
               fine_mz=None if mzf is None else mzf.tolist(),
               nonmonotone_coarse_above=nonmono,
               wall_s=time.time() - t0, params=PARAMS, provenance=meta)
    P_.dump(rec_path, rec)
    print(f"[t0 n={n} dt={dt:.2e} t={t_ns}ns] J_th={Jth/1e12:.5f}e12  "
          f"({time.time()-t0:.0f}s, nonmono={nonmono})")

elif mode == "sweep":
    Jlist = [float(x) for x in sys.argv[5].split(",")]
    dt = float(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] != "rule" else dt_rule(dxy)
    R = int(sys.argv[7]) if len(sys.argv) > 7 else 256
    nstep = int(round(t_max / dt))
    dt_code = int(round(np.log2(dt_rule(dxy) / dt)))   # 0 = rule, 1 = dt/2, ...
    for Je12 in Jlist:
        jidx = int(np.argmin(np.abs(J_GRID_E12 - Je12)))
        rec_path = OUT / f"sweep_n{n}_dt{dt:.3e}_J{Je12:.3f}{TAG}.json"
        if rec_path.exists():
            print("exists", rec_path.name); continue
        seed = 1000 * n + 10 * jidx + dt_code + SEED_OFFSET
        meta = P_.prov(mm, src, build)
        t0 = time.time()
        J = Je12 * 1e12
        b = mm.BatchedLLGGPU(R, grid, cfg(), dt, seed=seed); b.enable_demag()
        b.set_J([J] * R); b.set_T([T_K] * R); b.set_uniform(0, 0, 1)
        b.run(nstep)
        mz = avg_mz(b, R)
        nsw = int((mz < -0.5).sum())
        rec = dict(kind="P_sw", run_tag=TAG, mesh=n, dxy=dxy, dt=dt, dt_rule=dt_rule(dxy),
                   t_window=t_max, n_steps=nstep, T=T_K, J=J, N=R, n_sw=nsw,
                   P_sw=nsw / R, seed=seed, mz_final=mz.tolist(),
                   wall_s=time.time() - t0, params=PARAMS, provenance=meta)
        P_.dump(rec_path, rec)
        print(f"[sweep n={n} dt={dt:.2e}] J={Je12:.3f}e12  P={nsw}/{R}  "
              f"({time.time()-t0:.0f}s)", flush=True)
else:
    raise SystemExit("mode must be t0 or sweep")
