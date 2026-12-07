"""Why does the random-start periodic-film demo diverge GPU vs CPU even with the
fixed build?  Check field-by-field agreement and the growth of |m_gpu-m_cpu|
with step count (chaotic amplification of round-off vs a systematic error).

  python demo_divergence_check.py --root <checkout>
"""
import argparse, sys
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True)
ap.add_argument("--start", default="random", choices=["random", "smooth"])
a = ap.parse_args()
sys.path.insert(0, a.root)
from micromag_locate import add_micromag_to_path
print("module:", add_micromag_to_path(root=a.root))
import micromag as mm

mat = mm.Material.permalloy(); mat.alpha = 0.5
nx, ny, nz, d = 64, 64, 1, 5e-9
g = mm.StructuredGrid(nx, ny, nz, d, d, d)
if a.start == "random":
    rng = np.random.default_rng(7)
    r = rng.normal(size=(nz, ny, nx, 3))
else:   # smooth periodic texture
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    t1 = 2 * np.pi * x / nx; t2 = 2 * np.pi * y / ny
    r = np.stack([np.cos(t1) + 0.3, np.sin(t1) * np.cos(t2), 0.5 * np.sin(t2)], -1)
r /= np.linalg.norm(r, axis=-1, keepdims=True)
m = mm.VectorField3D(g); mm.from_numpy(m, r)

# field-by-field at t=0
pairs = [("demag", mm.DemagFieldPeriodic(g), mm.DemagFieldPeriodicGPU(g)),
         ("exch", mm.ExchangeField(mm.BoundaryCondition.Periodic),
          mm.ExchangeFieldGPU(g, mm.BoundaryCondition.Periodic))]
for name, fc, fg in pairs:
    Hc = mm.VectorField3D(g); fc.accumulate(m, mat, Hc)
    Hg = mm.VectorField3D(g); fg.accumulate(m, mat, Hg)
    hc, hg = mm.to_numpy(Hc), mm.to_numpy(Hg)
    print(f"{name:6s}: max|H_cpu| = {np.abs(hc).max():.3e}  max|dH| = {np.abs(hc-hg).max():.3e}")

dt = 1e-13
demag = mm.DemagFieldPeriodicGPU(g)
exch = mm.ExchangeFieldGPU(g, mm.BoundaryCondition.Periodic)
zee = mm.ZeemanFieldGPU(g, mm.Vec3(0, 0, 0))
ig = mm.RK4IntegratorGPU(g, dt); mg = mm.VectorField3D(g); mm.from_numpy(mg, r); ig.upload(mg)
heff = mm.EffectiveFieldSum(); heff.add(mm.DemagFieldPeriodic(g))
heff.add(mm.ExchangeField(mm.BoundaryCondition.Periodic))
ic = mm.RK4Integrator(dt); mc = mm.VectorField3D(g); mm.from_numpy(mc, r)
done = 0
for target in (1, 10, 30, 100, 300, 1000):
    while done < target:
        ig.step(mat, demag, exch, zee); ic.step(mc, mat, heff); done += 1
    o = mm.VectorField3D(g); ig.download(o)
    dm = np.abs(mm.to_numpy(o) - mm.to_numpy(mc)).max()
    print(f"step {done:5d}: max|m_gpu - m_cpu| = {dm:.3e}")
