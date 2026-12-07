"""A/B test of the demag FFT mode in one process: batch=3 (MICROMAG_DEMAG_FFT_SPLIT=0)
vs three per-component transforms (=1), plus the automatic choice.

For each grid: (1) field agreement — H_demag from the same random m in both
modes; (2) RK4IntegratorGPU ms/step (CUDA-graph replay, as in
benchmarks/_cs_tp_worker.py), modes alternated over ROUNDS rounds, median.

Usage: py -3 benchmarks/fft_share/ab_fft_split.py <build_python_dir> [out.json]
"""
import os, sys, json, time, statistics, subprocess, pathlib
build = sys.argv[1]
out_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, build)
import numpy as np
import micromag as mm

GRIDS = {"S2": (200, 50, 1), "C0": (50, 50, 4), "C1": (64, 64, 4), "C2": (90, 90, 4),
         "C3": (112, 112, 4), "S1": (128, 128, 4), "X1": (180, 180, 4), "X2": (224, 224, 4),
         "X3": (256, 256, 4), "X4": (320, 320, 4), "S3": (300, 300, 6), "S5": (500, 500, 10)}
ROUNDS = 5


def nsteps(cells):
    if cells < 50_000: return 200, 3000
    if cells < 300_000: return 100, 1500
    if cells < 1_000_000: return 50, 600
    return 20, 200


def make_demag(g, mode):
    if mode is None:
        os.environ.pop("MICROMAG_DEMAG_FFT_SPLIT", None)
    else:
        os.environ["MICROMAG_DEMAG_FFT_SPLIT"] = str(mode)
    d = mm.DemagFieldGPU(g)
    os.environ.pop("MICROMAG_DEMAG_FFT_SPLIT", None)
    return d


def field(g, demag, m, mat):
    H = mm.VectorField3D(g); H.set_uniform(mm.Vec3(0, 0, 0))
    demag.accumulate(m, mat, H)
    return mm.to_numpy(H)


def time_mode(g, demag, mat, fs, n):
    rk = mm.RK4IntegratorGPU(g, 5e-14)
    m0 = mm.VectorField3D(g); m0.set_uniform(mm.Vec3(1.0, 0.1, 0.0)); m0.normalize()
    rk.upload(m0); out = mm.VectorField3D(g)
    return rk, out


res = {}
for gid, (nx, ny, nz) in GRIDS.items():
    g = mm.StructuredGrid(nx, ny, nz, 3e-9, 3e-9, 3e-9)
    mat = mm.Material.permalloy()
    auto = make_demag(g, None).fft_split
    dem = {0: make_demag(g, 0), 1: make_demag(g, 1)}
    assert dem[0].fft_split is False and dem[1].fft_split is True
    rng = np.random.default_rng(1)
    m = mm.VectorField3D(g)
    v = rng.normal(size=(nx * ny * nz, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    for i in range(nx * ny * nz):
        m[i] = mm.Vec3(*v[i])
    H0, H1 = field(g, dem[0], m, mat), field(g, dem[1], m, mat)
    rel = float(np.abs(H1 - H0).max() / np.abs(H0).max())
    exch = mm.ExchangeFieldGPU(g)
    zee = mm.ZeemanFieldGPU(g, mm.Vec3(-24.6e3, 4.3e3, 0.0))
    fs = mm.FieldSumGPU(); fs.add(exch); fs.add(zee)
    nwarm, n = nsteps(nx * ny * nz)
    rks = {k: time_mode(g, dem[k], mat, fs, n) for k in (0, 1)}
    for k in (0, 1):
        rk, out = rks[k]
        for _ in range(nwarm): rk.step(mat, dem[k], fs)
        rk.download(out)
    t = {0: [], 1: []}
    for _ in range(ROUNDS):
        for k in (0, 1):
            rk, out = rks[k]
            t0 = time.perf_counter()
            for _ in range(n): rk.step(mat, dem[k], fs)
            rk.download(out)
            t[k].append((time.perf_counter() - t0) / n * 1e3)
    r = dict(cells=nx * ny * nz, auto_split=auto, field_rel_maxdiff=rel,
             ms_batch=statistics.median(t[0]), ms_split=statistics.median(t[1]),
             all_batch=t[0], all_split=t[1])
    r["speedup_split"] = r["ms_batch"] / r["ms_split"]
    res[gid] = r
    print(f"{gid} {nx*ny*nz:8d} auto_split={auto!s:5s} |dH|/|H|max={rel:.1e}  "
          f"batch {r['ms_batch']:.3f}  split {r['ms_split']:.3f} ms/step  "
          f"split speedup {r['speedup_split']:.3f}", flush=True)

if out_path:
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    out_path.write_text(json.dumps(dict(build=build, repo_head=head + "+dirty", gpu=os.environ.get("AB_GPU", "RTX 5060 Ti"),
                                        results=res), indent=1))
