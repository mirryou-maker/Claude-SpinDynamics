"""Periodic-GPU demag audit, part 3: rerun every result that used DemagFieldPeriodicGPU.

Run once per build (one build per process, the extension modules share a name):
  python rerun_affected.py --root D:/Claude-Code-R/Claude-SpinDynamics --tag v110
  python rerun_affected.py --root D:/Claude-Code-R/Claude-SD-layered   --tag fixed
then  python rerun_compare.py

Items
  nb19  notebooks/19_periodic_gpu_llg_loop.py, executed verbatim except that
        (i) the module is taken from --root and (ii) the PNG goes to this folder
        (<tag>_19_periodic_gpu_llg_loop.png). mz(x,t) arrays + RMS saved.
  nb18  notebooks/18_periodic_demag_gpu_bench.py is a wall-time benchmark; its
        timing does not depend on kernel values (the fix only changes the
        constructor's kernel precompute). Here we rerun its PHYSICS (same grids,
        same initial state, same fields, 25 RK4 steps) and save the final m.
        No timing is recorded (shared GPU; not a benchmark run).
  demo  Not a published result: an illustrative dynamic case that the bug DOES
        affect -- periodic 64x64x1 permalloy film, random start, RK4 relaxation
        (alpha=0.5) for 0.1 ns, GPU periodic vs CPU periodic.
"""
import argparse, os, sys, re
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--only", default="nb19,nb18,demo")
a = ap.parse_args()
HERE = Path(__file__).resolve().parent
NBDIR = Path("D:/Claude-Code-R/Claude-SpinDynamics/notebooks")
sys.path.insert(0, a.root)
from micromag_locate import add_micromag_to_path  # noqa: E402
where = add_micromag_to_path(prefer="gpu", root=a.root)
import micromag as mm  # noqa: E402
print(f"[{a.tag}] micromag from {where}  cuda={mm.cuda_available()}")
out = {}
only = a.only.split(",")

# ---------------------------------------------------------------- NB19 ----
if "nb19" in only:
    src = (NBDIR / "19_periodic_gpu_llg_loop.py").read_text(encoding="utf-8")
    src = src.replace("add_micromag_to_path()", f"add_micromag_to_path(root=r'{a.root}')")
    src = src.replace('out = os.path.join(os.path.dirname(__file__), "19_periodic_gpu_llg_loop.png")',
                      f'out = r"{HERE / (a.tag + "_19_periodic_gpu_llg_loop.png")}"')
    assert f"{a.tag}_19_" in src, "output redirect failed"
    ns = {"__file__": str(NBDIR / "19_periodic_gpu_llg_loop.py"), "__name__": "__nb19__"}
    exec(compile(src, "nb19", "exec"), ns)
    out["nb19_mz_gpu"] = ns["mz_t_gpu"]; out["nb19_mz_cpu"] = ns["mz_t_cpu"]
    out["nb19_rms"] = np.array(ns["rms_err"])

# ---------------------------------------------------------------- NB18 ----
if "nb18" in only:
    mat = mm.Material.permalloy()
    for nx, ny, nz in [(32, 32, 4), (64, 64, 8), (128, 128, 16)]:
        g = mm.StructuredGrid(nx, ny, nz, 5e-9, 5e-9, 5e-9)
        m = mm.VectorField3D(g); arr = mm.to_numpy(m)
        arr[..., 0] = 1.0; arr[..., 1] = 0.0; arr[..., 2] = 0.0; mm.from_numpy(m, arr)
        exch = mm.ExchangeFieldGPU(g); zee = mm.ZeemanFieldGPU(g, mm.Vec3(0, 0, 80e3))
        demag = mm.DemagFieldPeriodicGPU(g)
        integ = mm.RK4IntegratorGPU(g, 1e-13); integ.upload(m)
        for _ in range(25):
            integ.step(mat, demag, exch, zee)
        mo = mm.VectorField3D(g); integ.download(mo)
        out[f"nb18_{nx}x{ny}x{nz}_m"] = mm.to_numpy(mo).copy()
        print(f"  nb18 {nx}x{ny}x{nz}: <m> = {out[f'nb18_{nx}x{ny}x{nz}_m'].reshape(-1,3).mean(0)}")

# ---------------------------------------------------------------- demo ----
if "demo" in only:
    mat = mm.Material.permalloy(); mat.alpha = 0.5
    nx, ny, nz, d = 64, 64, 1, 5e-9
    g = mm.StructuredGrid(nx, ny, nz, d, d, d)
    rng = np.random.default_rng(7)
    r = rng.normal(size=(nz, ny, nx, 3)); r /= np.linalg.norm(r, axis=-1, keepdims=True)
    dt, nsteps = 1e-13, 1000
    # GPU periodic
    m = mm.VectorField3D(g); mm.from_numpy(m, r)
    demag = mm.DemagFieldPeriodicGPU(g)
    exch = mm.ExchangeFieldGPU(g, mm.BoundaryCondition.Periodic)
    zee = mm.ZeemanFieldGPU(g, mm.Vec3(0, 0, 0))
    integ = mm.RK4IntegratorGPU(g, dt); integ.upload(m)
    for _ in range(nsteps):
        integ.step(mat, demag, exch, zee)
    mo = mm.VectorField3D(g); integ.download(mo); out["demo_gpu"] = mm.to_numpy(mo).copy()
    # CPU periodic
    m = mm.VectorField3D(g); mm.from_numpy(m, r)
    heff = mm.EffectiveFieldSum()
    heff.add(mm.DemagFieldPeriodic(g)); heff.add(mm.ExchangeField(mm.BoundaryCondition.Periodic))
    ic = mm.RK4Integrator(dt)
    for _ in range(nsteps):
        ic.step(m, mat, heff)
    out["demo_cpu"] = mm.to_numpy(m).copy()
    d_ = np.abs(out["demo_gpu"] - out["demo_cpu"]).max()
    print(f"  demo: max|m_gpu - m_cpu| after {nsteps*dt*1e9:.2f} ns = {d_:.3e}")

np.savez_compressed(HERE / f"rerun_{a.tag}.npz", **out)
print(f"[{a.tag}] saved rerun_{a.tag}.npz")
