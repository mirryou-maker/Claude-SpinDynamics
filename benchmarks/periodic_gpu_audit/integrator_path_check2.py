"""Follow-up to integrator_path_check.py: does RK4IntegratorGPU with
DemagFieldPeriodicGPU move m at all, and which effective field does it see?
Compare GPU-step dm against CPU-step dm for: periodic demag only (A=0),
and against a CPU step with H_demag removed / sign-flipped / doubled.
  python integrator_path_check2.py --root <checkout>
"""
import argparse, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
sys.path.insert(0, a.root)
from micromag_locate import add_micromag_to_path
print("module:", add_micromag_to_path(root=a.root))
import micromag as mm
nx, ny, nz, d = 64, 64, 1, 5e-9
g = mm.StructuredGrid(nx, ny, nz, d, d, d)
z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
t1 = 2*np.pi*x/nx; t2 = 2*np.pi*y/ny
r = np.stack([np.cos(t1)+0.3, np.sin(t1)*np.cos(t2), 0.5*np.sin(t2)], -1)
r /= np.linalg.norm(r, axis=-1, keepdims=True)
dt = 1e-14
mat = mm.Material.permalloy(); mat.A_exchange = 0.0
zg = mm.ZeemanFieldGPU(g, mm.Vec3(0, 0, 0)); eg = mm.ExchangeFieldGPU(g)
for integ_name in ("RK4IntegratorGPU", "HeunIntegratorGPU", "RK45IntegratorGPU"):
    for dk in ("periodic", "open"):
        dg = mm.DemagFieldPeriodicGPU(g) if dk == "periodic" else mm.DemagFieldGPU(g)
        if integ_name == "RK45IntegratorGPU":
            ig = mm.RK45IntegratorGPU(g)
        else:
            ig = getattr(mm, integ_name)(g, dt)
        mg = mm.VectorField3D(g); mm.from_numpy(mg, r); ig.upload(mg)
        try:
            ig.step(mat, dg, eg, zg)
        except TypeError as e:
            print(integ_name, dk, "step signature differs:", str(e).splitlines()[0]); continue
        o = mm.VectorField3D(g); ig.download(o)
        print(f"{integ_name:18s} demag={dk:8s}: max|m_after - m0| = {np.abs(mm.to_numpy(o)-r).max():.3e}")
# CPU reference one step
dc = mm.DemagFieldPeriodic(g); h = mm.EffectiveFieldSum(); h.add(dc)
mc = mm.VectorField3D(g); mm.from_numpy(mc, r); mm.RK4Integrator(dt).step(mc, mat, h)
print(f"CPU RK4 periodic demag only: max|m_after - m0| = {np.abs(mm.to_numpy(mc)-r).max():.3e}")
