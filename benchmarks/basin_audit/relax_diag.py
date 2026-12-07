"""Basin audit: does the SI P1 relaxation converge, and is its basin a dt artefact?

Same Co/Pt disk + seed as benchmarks/sensitivity/_p1_worker.py. For each (D/Dc, dt,
max_steps) reports steps used, final max torque, Q, <mz>, energy-free diagnostics.
Usage: python relax_diag.py <build_python_dir> <out_json> [cfg_json]
"""
import os, sys, json, math, subprocess
import numpy as np
build_dir, out_json = sys.argv[1], sys.argv[2]
cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, build_dir)
import micromag as mm

Ms, A, K = 800e3, 15e-12, 0.8e6
NX, NY, NZ, DX, DZ = 100, 100, 1, 2e-9, 1e-9
DC = 4 * math.sqrt(A * K) / math.pi
DD = cfg.get("DD", [0.68, 0.91])
DTS = cfg.get("dts", [1e-12, 5e-13, 2e-13, 1e-13])
STEPS = cfg.get("steps", [20000, 80000])

def seed(g):
    m = mm.VectorField3D(g)
    for iy in range(NY):
        for ix in range(NX):
            rx = (ix - NX//2)*DX; ry = (iy - NY//2)*DX
            m[ix + NX*iy] = mm.Vec3(0, 0, -1.0 if rx*rx + ry*ry < (20e-9)**2 else 1.0)
    return m

def run(D, dt, steps):
    g = mm.StructuredGrid(NX, NY, NZ, DX, DX, DZ)
    mat = mm.Material(); mat.Ms = Ms; mat.A_exchange = A; mat.K_uniaxial = K
    mat.easy_axis = mm.Vec3(0, 0, 1); mat.alpha = 0.3
    demag = mm.DemagFieldGPU(g); exch = mm.ExchangeFieldGPU(g)
    dmi = mm.InterfacialDMIFieldGPU(g, D); ani = mm.UniaxialAnisotropyFieldGPU(g)
    fs = mm.FieldSumGPU(); fs.add(exch); fs.add(dmi); fs.add(ani)
    rel = mm.RelaxGPU(g); o = mm.RelaxGPUOptions()
    o.max_steps = steps; o.threshold = 1e-4*Ms; o.dt = dt
    m = seed(g); rel.upload(m)
    n = rel.run(mat, demag, fs, o)
    tq = rel.max_torque_now(mat, demag, fs)
    rel.download(m)
    a = np.asarray(mm.to_numpy(m))
    return {"DD": D/DC, "dt": dt, "max_steps": steps, "steps_ret": int(n),
            "max_torque_Am": tq, "converged": bool(tq < 1e-4*Ms),
            "Q": float(mm.topological_charge_Q(m)), "mz": float(a[..., 2].mean()),
            "n_core_cells": int((a[..., 2] < 0).sum())}

res = []
MODULE_COMMIT = os.environ.get("MODULE_COMMIT", "unknown")
for dd in DD:
    for dt in DTS:
        for st in STEPS:
            r = run(round(dd*DC, 6), dt, st); res.append(r)
            print(json.dumps(r), flush=True)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                        cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
json.dump({"build_dir": build_dir, "module_commit": MODULE_COMMIT, "repo_head": commit, "results": res}, open(out_json, "w"), indent=1)
