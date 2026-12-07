"""Share of GPU kernel time spent in FFT kernels, Claude-SD (cuFFT float32
build, RK4IntegratorGPU) vs mumax3 (RK4, f32), on the throughput-campaign grids
X2 (224x224x4), S3 (300x300x6) and S5 (500x500x10).  Supports (or refutes) the
manuscript's statement that above the crossover the comparison is cuFFT-bound.

Method: Nsight Systems trace (CUDA graphs traced per node), kernel summary
(cuda_gpu_kern_sum); a kernel counts as FFT if its name contains "fft"
(cuFFT's regular_fft / vector_fft / ... families).  Fractions, not absolute
timings, are reported, so they are insensitive to host load.

Run (repo root):  py -3 benchmarks/fft_share/profile_fft_share.py
Writes fft_share.json and the nsys reports into benchmarks/fft_share/.
"""
import csv, io, json, os, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NSYS = r"C:/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe"
MUMAX3 = r"D:/Mumax3/mumax3.exe"
PY = sys.executable
GRIDS = {"X2": (224, 224, 4), "S3": (300, 300, 6), "S5": (500, 500, 10)}
NSTEP = {"X2": 400, "S3": 200, "S5": 60}

CS_WORKER = r'''
import os, sys
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, r"{build}")
import micromag as mm
nx, ny, nz, n = {nx}, {ny}, {nz}, {n}
g = mm.StructuredGrid(nx, ny, nz, 3e-9, 3e-9, 3e-9)
mat = mm.Material.permalloy()
demag = mm.DemagFieldGPU(g); exch = mm.ExchangeFieldGPU(g)
zee = mm.ZeemanFieldGPU(g, mm.Vec3(-24.6e3, 4.3e3, 0.0))
fs = mm.FieldSumGPU(); fs.add(exch); fs.add(zee)
rk = mm.RK4IntegratorGPU(g, 5e-14)
m0 = mm.VectorField3D(g); m0.set_uniform(mm.Vec3(1.0, 0.1, 0.0)); m0.normalize()
rk.upload(m0)
for _ in range(n):
    rk.step(mat, demag, fs)
rk.download(m0)
'''

MX3 = """SetGridSize({nx}, {ny}, {nz})
SetCellSize(3e-9, 3e-9, 3e-9)
Msat = 860e3
Aex = 13e-12
alpha = 0.02
setsolver(4)
FixDt = 5e-14
m = uniform(1, 0.1, 0)
B_ext = vector(-24.6e-3, 4.3e-3, 0)
steps({n})
"""


def nsys_kern(rep):
    out = subprocess.run([NSYS, "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv",
                          "--force-export=true", str(rep)], capture_output=True, text=True).stdout
    txt = out[out.index("Time (%)"):] if "Time (%)" in out else out
    rows = list(csv.DictReader(io.StringIO(txt)))
    tot = sum(float(r["Total Time (ns)"]) for r in rows)
    fft = sum(float(r["Total Time (ns)"]) for r in rows if "fft" in r["Name"].lower())
    top = sorted(rows, key=lambda r: -float(r["Total Time (ns)"]))[:6]
    return dict(total_kernel_ns=tot, fft_ns=fft, fft_share=fft / tot,
                top=[(r["Name"][:90], round(float(r["Time (%)"]), 1)) for r in top])


def profile(tag, cmd):
    rep = HERE / f"{tag}.nsys-rep"
    subprocess.run([NSYS, "profile", "--trace=cuda", "--cuda-graph-trace=node", "--sample=none",
                    "--cpuctxsw=none", "--force-overwrite=true", "-o", str(rep.with_suffix(""))] + cmd,
                   check=True, capture_output=True)
    return nsys_kern(rep)


res = {}
env_build = str(ROOT / "build/windows-msvc-cuda-f32/python")
for gid, (nx, ny, nz) in GRIDS.items():
    n = NSTEP[gid]
    w = HERE / f"_cs_{gid}.py"
    w.write_text(CS_WORKER.format(build=env_build, nx=nx, ny=ny, nz=nz, n=n))
    res[f"csd_f32_{gid}"] = profile(f"csd_f32_{gid}", [PY, str(w)])
    s = HERE / f"_mx_{gid}.mx3"
    s.write_text(MX3.format(nx=nx, ny=ny, nz=nz, n=n))
    res[f"mumax3_{gid}"] = profile(f"mumax3_{gid}", [MUMAX3, "-f", "-o", str(HERE / f"_mx_{gid}.out"), str(s)])
    for k in (f"csd_f32_{gid}", f"mumax3_{gid}"):
        print(f"{k:16s} cells={nx*ny*nz:8d}  FFT share of kernel time = {res[k]['fft_share']*100:5.1f}%", flush=True)

head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
(HERE / "fft_share.json").write_text(json.dumps(dict(repo_head=head, results=res), indent=1))
