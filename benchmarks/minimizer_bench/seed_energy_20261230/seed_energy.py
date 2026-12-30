"""Energy of the skx_K5_D2 seed (SI L689 "seed's (-7.47e-17 J)"), evaluated with the
same f64 GPU field set as perturb/perturb_seed.py "eval" mode (demag+exchange+uniaxial+
interfacial DMI, 64x64x1, 3 nm, Ms=580e3, A=15e-12, K=0.2e6+5e6/7, D=0.5e-3+9e-3/7),
on the unperturbed mumax3 NeelSkyrmion(1,-1) seed OVF and on the 100 perturbed seeds."""
import os, sys, json, pathlib, subprocess, datetime
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, str(ROOT / "build/windows-msvc-cuda/python"))
import micromag as mm
K, D = 0.2e6 + 5 * 1e6 / 7, 0.5e-3 + 2 * 4.5e-3 / 7
SEED = ROOT / "benchmarks/basin_audit/mumax3_NeelSkyrmion_1_m1_seed_64x64_3nm.ovf"
def read_ovf(p):
    with open(p, "rb") as f:
        while b"Begin: Data" not in f.readline(): pass
        np.fromfile(f, "<f4", 1); return np.fromfile(f, "<f4", 3*64*64).reshape(1, 64, 64, 3).astype(float)
g = mm.StructuredGrid(64, 64, 1, 3e-9, 3e-9, 3e-9)
t = mm.Material(); t.Ms = 580e3; t.A_exchange = 15e-12; t.K_uniaxial = K; t.easy_axis = mm.Vec3(0, 0, 1)
dm = mm.DemagFieldGPU(g); ex = mm.ExchangeFieldGPU(g); an = mm.UniaxialAnisotropyFieldGPU(g); dmi = mm.InterfacialDMIFieldGPU(g, D)
def energy(a):
    m = mm.VectorField3D(g); mm.from_numpy(m, a / np.linalg.norm(a, axis=-1, keepdims=True))
    parts = {f.name() if callable(getattr(f, "name", None)) else str(i): float(f.energy(m, t))
             for i, f in enumerate((dm, ex, an, dmi))}
    return sum(parts.values()), parts, float(a[..., 2].mean())
E0, parts0, mz0 = energy(read_ovf(SEED))
pert = []
for i in range(100):
    p = ROOT / f"benchmarks/minimizer_bench/perturb/seed_{i}.npy"
    if p.exists():
        pert.append(energy(np.load(p))[0])
out = {"generated": datetime.datetime.now().isoformat(timespec="seconds"),
       "repo_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
       "module": "build/windows-msvc-cuda/python (float64 cuFFT)",
       "seed_file": str(SEED.relative_to(ROOT)), "K_J_m3": K, "D_J_m2": D,
       "seed_E_J": E0, "seed_E_parts_J": parts0, "seed_mean_mz": mz0,
       "perturbed_seeds_n": len(pert),
       "perturbed_seed_E_min_J": min(pert) if pert else None,
       "perturbed_seed_E_max_J": max(pert) if pert else None}
(HERE / "seed_energy.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
