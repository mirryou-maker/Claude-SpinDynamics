"""Diagnose RelaxGPU collapse on one phase-map cell (ik,jd) vs D sign and solver."""
import os, sys, json
import numpy as np
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, sys.argv[1])
import micromag as mm
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
Ms, A, NX, DX = 580e3, 15e-12, 64, 3e-9
D_values = np.linspace(0.5e-3, 5.0e-3, 8); K_values = np.linspace(0.2e6, 1.2e6, 8)
def neel_seed_np(R=12e-9):
    a = np.zeros((1, NX, NX, 3)); cx = (NX - 1) / 2.0
    for iy in range(NX):
        for ix in range(NX):
            rx = (ix - cx) * DX; ry = (iy - cx) * DX; r = np.hypot(rx, ry)
            th = np.pi * (1 - r / R) if r < R else 0.0
            a[0, iy, ix] = [np.sin(th) * rx / r, np.sin(th) * ry / r, -np.cos(th)]
    return a / np.linalg.norm(a, axis=-1, keepdims=True)
ik, jd = int(sys.argv[2]), int(sys.argv[3])
g = mm.StructuredGrid(NX, NX, 1, DX, DX, DX)
m0 = mm.VectorField3D(g); mm.from_numpy(m0, neel_seed_np())
print("seed Q", mm.topological_charge_Q(m0))
for sgn in (+1, -1):
    demag = mm.DemagFieldGPU(g); exch = mm.ExchangeFieldGPU(g)
    ani = mm.UniaxialAnisotropyFieldGPU(g); dmi = mm.InterfacialDMIFieldGPU(g, sgn * D_values[jd])
    fs = mm.FieldSumGPU(); fs.add(exch); fs.add(ani); fs.add(dmi)
    mat = mm.Material(); mat.Ms = Ms; mat.A_exchange = A; mat.K_uniaxial = K_values[ik]
    mat.easy_axis = mm.Vec3(0, 0, 1); mat.alpha = 1.0
    s = mm.RelaxGPU(g); o = mm.RelaxGPUOptions(); o.threshold = 0.05; o.check_every = 500
    s.upload(m0); tr = []
    for chunk in range(12):
        o.max_steps = 500; n = s.run(mat, demag, fs, o)
        out = mm.VectorField3D(g); s.download(out)
        tr.append((n, round(float(mm.topological_charge_Q(out)), 3)))
        s.upload(out)
    print(f"D={sgn*D_values[jd]:.2e} K={K_values[ik]:.2e} relax Q trace (500-step chunks):", tr)
