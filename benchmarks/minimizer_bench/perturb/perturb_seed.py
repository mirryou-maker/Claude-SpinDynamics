"""BB outcome sensitivity: the skx_K5_D2 seed (mumax3 NeelSkyrmion(1,-1), K=0.914 MJ/m3,
D=1.79 mJ/m2; ground state uniform) plus 1e-6 random perturbations (10 seeds), relaxed by
mumax3 Minimize() and Claude-SD MinimizeBBGPU f64/f32. Reports final <mz>, E (one f64
evaluator) and steps. Usage: python perturb_seed.py <f64_build> <f32_build> <mumax3_exe>"""
import os, sys, re, json, subprocess, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
f64, f32, exe = sys.argv[1:4]
NP = int(os.environ.get("NP", "10"))
K, D = 0.2e6 + 5 * 1e6 / 7, 0.5e-3 + 2 * 4.5e-3 / 7
SEED = HERE.parent.parent / "basin_audit/mumax3_NeelSkyrmion_1_m1_seed_64x64_3nm.ovf"
def read_ovf(p):
    with open(p, "rb") as f:
        while b"Begin: Data" not in f.readline(): pass
        np.fromfile(f, "<f4", 1); return np.fromfile(f, "<f4", 3*64*64).reshape(1, 64, 64, 3).astype(float)
def write_ovf(p, a):
    h = ["# OOMMF OVF 2.0", "# Segment count: 1", "# Begin: Segment", "# Begin: Header", "# meshtype: rectangular",
         "# meshunit: m", "# xmin: 0", "# ymin: 0", "# zmin: 0", "# xmax: 1.92e-07", "# ymax: 1.92e-07", "# zmax: 3e-09",
         "# valuedim: 3", "# xbase: 1.5e-09", "# ybase: 1.5e-09", "# zbase: 1.5e-09", "# xnodes: 64", "# ynodes: 64",
         "# znodes: 1", "# xstepsize: 3e-09", "# ystepsize: 3e-09", "# zstepsize: 3e-09", "# End: Header", "# Begin: Data Text"]
    b = "\n".join(f"{v[0]:.9e} {v[1]:.9e} {v[2]:.9e}" for v in a.reshape(-1, 3))
    p.write_bytes(("\n".join(h) + "\n" + b + "\n# End: Data Text\n# End: Segment\n").encode())
base = read_ovf(SEED); base /= np.linalg.norm(base, axis=-1, keepdims=True)
seeds = []
for i in range(NP):
    a = base + 1e-6 * np.random.default_rng(i).standard_normal(base.shape)
    a /= np.linalg.norm(a, axis=-1, keepdims=True); seeds.append(a)
    write_ovf(HERE / f"seed_{i}.ovf", a)
code = r'''
import os, sys, json, numpy as np
if os.name == "nt": os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, sys.argv[1]); import micromag as mm
K, D, mode = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
g = mm.StructuredGrid(64, 64, 1, 3e-9, 3e-9, 3e-9)
t = mm.Material(); t.Ms = 580e3; t.A_exchange = 15e-12; t.K_uniaxial = K; t.easy_axis = mm.Vec3(0, 0, 1)
dm = mm.DemagFieldGPU(g); ex = mm.ExchangeFieldGPU(g); an = mm.UniaxialAnisotropyFieldGPU(g); dmi = mm.InterfacialDMIFieldGPU(g, D)
fs = mm.FieldSumGPU(); fs.add(ex); fs.add(an); fs.add(dmi)
out = []
for p in sys.argv[5:]:
    a = np.load(p); m = mm.VectorField3D(g); mm.from_numpy(m, a / np.linalg.norm(a, axis=-1, keepdims=True))
    if mode == "run":
        b = mm.MinimizeBBGPU(g); b.upload(m); n = int(b.run(t, dm, fs, mm.MinimizeBBGPUOptions())); b.download(m)
    else:
        n = None
    E = sum(f.energy(m, t) for f in (dm, ex, an, dmi))
    out.append(dict(steps=n, mz=float(np.asarray(mm.to_numpy(m))[..., 2].mean()), E=float(E)))
print("JSON" + json.dumps(out))
'''
def call(build, mode, files):
    r = subprocess.run([sys.executable, "-c", code, build, str(K), str(D), mode] + [str(f) for f in files],
                       capture_output=True, text=True)
    return json.loads(r.stdout.split("JSON")[-1])
npys = []
for i, a in enumerate(seeds):
    np.save(HERE / f"seed_{i}.npy", a); npys.append(HERE / f"seed_{i}.npy")
res = {"csd_bb_f64": call(f64, "run", npys), "csd_bb_f32": call(f32, "run", npys)}
mx = []
for i in range(NP):
    scr = HERE / "_p.mx3"
    scr.write_text(f"""SetGridSize(64, 64, 1)
SetCellSize(3e-9, 3e-9, 3e-9)
Msat = 580e3
Aex = 15e-12
Ku1 = {K:.9e}
AnisU = vector(0, 0, 1)
Dind = {D:.9e}
m.LoadFile("{(HERE / f'seed_{i}.ovf').as_posix()}")
n0 := step
Minimize()
print("NSTEP", step - n0)
saveas(m, "fin")
""")
    od = HERE / f"_mx_{i}.out"
    t = subprocess.run([exe, "-f", "-o", str(od), str(scr)], capture_output=True, text=True).stdout
    a = read_ovf(od / "fin.ovf"); np.save(HERE / f"mx_{i}.npy", a)
    mx.append(int(re.search(r"NSTEP\s+(\S+)", t).group(1)))
ev = call(f64, "eval", [HERE / f"mx_{i}.npy" for i in range(NP)])
for e, n in zip(ev, mx): e["steps"] = n
res["mx_minimize"] = ev
(HERE / "perturb_seed.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, [(r["steps"], round(r["mz"], 3), "%.2e" % r["E"]) for r in v])
