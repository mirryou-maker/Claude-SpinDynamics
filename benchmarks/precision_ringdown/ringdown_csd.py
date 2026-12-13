"""Low-damping ringdown with Claude-SD (see README.md).

usage: python ringdown_csd.py <build-dir-with-python-module> <out.npz> [dt] [t_end] [alpha]
"""
import os
import sys
import time

import numpy as np

build, out = sys.argv[1], sys.argv[2]
dt = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-13
t_end = float(sys.argv[4]) if len(sys.argv) > 4 else 100e-9
alpha = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-5

if os.name == "nt":
    os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, build)
import micromag as mm  # noqa: E402

mu0 = 4e-7 * np.pi
grid = mm.StructuredGrid(32, 32, 1, 5e-9, 5e-9, 5e-9)
mat = mm.Material.permalloy()
mat.Ms, mat.A_exchange, mat.K_uniaxial, mat.alpha = 140e3, 3.65e-12, 0.0, alpha

th = np.deg2rad(2.0)
m = mm.VectorField3D(grid)
m.set_uniform(mm.Vec3(np.cos(th), 0.0, np.sin(th)))

demag = mm.DemagFieldGPU(grid)
exch = mm.ExchangeFieldGPU(grid)
zee = mm.ZeemanFieldGPU(grid, mm.Vec3(0.1 / mu0, 0.0, 0.0))
integ = mm.RK4IntegratorGPU(grid, dt)
integ.upload(m)

n = int(round(t_end / dt))
every = max(1, int(round(5e-12 / dt)))  # sample every 5 ps
ts, ms = [0.0], [mm.mean_magnetization(m)]
t0 = time.perf_counter()
for k in range(1, n + 1):
    integ.step(mat, demag, exch, zee)
    if k % every == 0:
        integ.download(m)
        ts.append(k * dt)
        ms.append(mm.mean_magnetization(m))
wall = time.perf_counter() - t0
np.savez(out, t=np.array(ts), m=np.array(ms, float), dt=dt, alpha=alpha, wall=wall,
         float32=bool(mm.gpu_float32()), build=build)
print(f"{out}: {n} steps, wall {wall:.1f} s, final m = {ms[-1]}")
