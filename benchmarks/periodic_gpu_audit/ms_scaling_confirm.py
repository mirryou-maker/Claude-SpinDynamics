"""Confirm the root cause of the integrator-path defect (Bug B):
DemagFieldPeriodicGPU::accumulate_gpu_ptr copies the unit vector m into the FFT
buffer without multiplying by Ms (the open-BC DemagFieldGPU does scale_copy by
Ms), so H_demag in every GPU integrator is (1/Ms) x the correct field.
Test: GPU RK4, Ms = 8e5, A = 0, periodic demag only  vs  CPU RK4 with Ms = 1
(LLG torque here depends on Ms only through H_demag = -N Ms m). 100 steps.
  python ms_scaling_confirm.py --root <checkout>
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
dt, n = 1e-11, 100     # long steps so the 1/Ms-weak field moves m measurably
mat = mm.Material.permalloy(); mat.A_exchange = 0.0
ig = mm.RK4IntegratorGPU(g, dt); mg = mm.VectorField3D(g); mm.from_numpy(mg, r); ig.upload(mg)
dg, eg, zg = mm.DemagFieldPeriodicGPU(g), mm.ExchangeFieldGPU(g), mm.ZeemanFieldGPU(g, mm.Vec3(0,0,0))
for _ in range(n): ig.step(mat, dg, eg, zg)
o = mm.VectorField3D(g); ig.download(o); mgpu = mm.to_numpy(o)
def cpu(Ms):
    m1 = mm.Material.permalloy(); m1.A_exchange = 0.0; m1.Ms = Ms
    h = mm.EffectiveFieldSum(); h.add(mm.DemagFieldPeriodic(g))
    mc = mm.VectorField3D(g); mm.from_numpy(mc, r); ic = mm.RK4Integrator(dt)
    for _ in range(n): ic.step(mc, m1, h)
    return mm.to_numpy(mc)
c1, c8 = cpu(1.0), cpu(8e5)
print(f"GPU(Ms=8e5) moved max|dm| = {np.abs(mgpu-r).max():.3e}")
print(f"CPU(Ms=1)   moved max|dm| = {np.abs(c1-r).max():.3e};  max|m_GPU - m_CPU(Ms=1)|   = {np.abs(mgpu-c1).max():.3e}")
print(f"CPU(Ms=8e5) moved max|dm| = {np.abs(c8-r).max():.3e};  max|m_GPU - m_CPU(Ms=8e5)| = {np.abs(mgpu-c8).max():.3e}")
