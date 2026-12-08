# Recheck (2026-12-06) of Fig. S2(a): the panel-(a) skyrmion of
# benchmarks/paper_figs/scirep/showcase/figure/make_skyrmion_edge.py, same
# parameters/seed/solver (MinimizeGPU), run with the current code. Reports how
# far the minimiser moved m from the seed (the pre-a24ab7f MinimizeGPU accepted
# uphill steps, so m stayed at the seed) and the RelaxGPU result for comparison.
import sys, os, json, pathlib, subprocess
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "build/windows-msvc-cuda/python"))
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
import micromag as mm
Ms, A, K, alpha = 800e3, 15e-12, 0.8e6, 0.3
NX = NY = 100; NZ = 1; DX = 2e-9; DZ = 1e-9; D = 3.0e-3
g = mm.StructuredGrid(NX, NY, NZ, DX, DX, DZ)
mat = mm.Material(); mat.Ms = Ms; mat.A_exchange = A; mat.K_uniaxial = K
mat.easy_axis = mm.Vec3(0, 0, 1); mat.alpha = alpha
R_sk, w = 15e-9, 5e-9
def seed():
    m = mm.VectorField3D(g)
    for iy in range(NY):
        for ix in range(NX):
            rx = (ix - NX//2)*DX; ry = (iy - NY//2)*DX; r = np.hypot(rx, ry)
            th = 2*np.arctan2(np.sinh(R_sk/w), np.sinh(r/w)) if r > 0 else np.pi
            ux, uy = (rx/r, ry/r) if r > 0 else (0.0, 0.0)
            m[ix + NX*iy] = mm.Vec3(np.sin(th)*ux, np.sin(th)*uy, np.cos(th))
    return m
def fields():
    demag = mm.DemagFieldGPU(g); exch = mm.ExchangeFieldGPU(g)
    dmi = mm.InterfacialDMIFieldGPU(g, D); ani = mm.UniaxialAnisotropyFieldGPU(g)
    fs = mm.FieldSumGPU(); fs.add(exch); fs.add(dmi); fs.add(ani)
    return demag, (exch, dmi, ani), fs
def radius(a):  # area of mz<0 -> equivalent radius
    return float(np.sqrt((a[..., 2] < 0).sum() * DX * DX / np.pi))
m0 = seed(); a0 = np.asarray(mm.to_numpy(m0))
# KINDS=minimize_bb (2026-12-08, v1.3.0): Barzilai-Borwein = mumax3 Minimize(),
# default stop; merged into the existing JSON so the older entries are kept.
KINDS = os.environ.get("KINDS", "minimize,relax").split(",")
_old = HERE / "panel_a_recheck.json"
out = json.loads(_old.read_text()) if _old.exists() else {}
out.update({"repo_head": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip(),
       "seed": {"Q": float(mm.topological_charge_Q(m0)), "R_nm": radius(a0) * 1e9}})
for name in KINDS:
    m = seed(); demag, keep, fs = fields()
    if name == "minimize":
        r = mm.MinimizeGPU(g); o = mm.MinimizeGPUOptions()   # defaults, as in the figure script
    elif name == "minimize_bb":
        r = mm.MinimizeBBGPU(g); o = mm.MinimizeBBGPUOptions()   # defaults (mumax3 stop)
    else:
        r = mm.RelaxGPU(g); o = mm.RelaxGPUOptions(); o.max_steps = 2_000_000
    r.upload(m); steps = r.run(mat, demag, fs, o); r.download(m)
    a = np.asarray(mm.to_numpy(m))
    out[name] = {"steps": int(steps), "Q": float(mm.topological_charge_Q(m)), "R_nm": radius(a) * 1e9,
                 "max_abs_dm_from_seed": float(np.abs(a - a0).max())}
    if name == "minimize_bb":
        out[name].update({"converged": bool(r.converged), "max_torque_Am": float(r.max_torque)})
    print(name, out[name], flush=True)
    np.save(HERE / f"m_{name}.npy", a)
print(out["seed"])
(HERE / "panel_a_recheck.json").write_text(json.dumps(out, indent=1))
