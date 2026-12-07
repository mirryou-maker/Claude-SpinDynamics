"""Isolate which term makes RK4IntegratorGPU differ from RK4Integrator (CPU) in
one step on a smooth periodic 64x64x1 texture, although the host-side
accumulate() of every field agrees to 1e-10 A/m.

  python integrator_path_check.py --root <checkout>
"""
import argparse, sys
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True)
a = ap.parse_args()
sys.path.insert(0, a.root)
from micromag_locate import add_micromag_to_path
print("module:", add_micromag_to_path(root=a.root))
import micromag as mm

nx, ny, nz, d = 64, 64, 1, 5e-9
g = mm.StructuredGrid(nx, ny, nz, d, d, d)
z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
t1 = 2 * np.pi * x / nx; t2 = 2 * np.pi * y / ny
r = np.stack([np.cos(t1) + 0.3, np.sin(t1) * np.cos(t2), 0.5 * np.sin(t2)], -1)
r /= np.linalg.norm(r, axis=-1, keepdims=True)
dt = 1e-14


def one_step(mat, demag_kind, exch_bc, nsteps=10):
    if demag_kind == "periodic":
        dg, dc = mm.DemagFieldPeriodicGPU(g), mm.DemagFieldPeriodic(g)
    else:
        dg, dc = mm.DemagFieldGPU(g), mm.DemagField(g)
    eg = mm.ExchangeFieldGPU(g, exch_bc); ec = mm.ExchangeField(exch_bc)
    zg = mm.ZeemanFieldGPU(g, mm.Vec3(0, 0, 0))
    ig = mm.RK4IntegratorGPU(g, dt); mg = mm.VectorField3D(g); mm.from_numpy(mg, r); ig.upload(mg)
    h = mm.EffectiveFieldSum(); h.add(dc); h.add(ec)
    ic = mm.RK4Integrator(dt); mc = mm.VectorField3D(g); mm.from_numpy(mc, r)
    for _ in range(nsteps):
        ig.step(mat, dg, eg, zg); ic.step(mc, mat, h)
    o = mm.VectorField3D(g); ig.download(o)
    mo, mcn = mm.to_numpy(o), mm.to_numpy(mc)
    return np.abs(mo - mcn).max(), np.abs(mcn - r).max()


for A in (1.3e-11, 0.0):
    for dk in ("periodic", "open"):
        for bc in (mm.BoundaryCondition.Periodic, mm.BoundaryCondition.Neumann):
            mat = mm.Material.permalloy(); mat.A_exchange = A
            err, mv = one_step(mat, dk, bc)
            print(f"A={A:.1e} demag={dk:8s} exch_bc={str(bc):32s}: 10 steps dt=1e-14  "
                  f"max|m_gpu-m_cpu| = {err:.3e}  (max|dm| moved = {mv:.3e})")
