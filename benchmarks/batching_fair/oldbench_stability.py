"""Stability check of the withdrawn bench_batching.py multicell config (2x2x1 nm cells, dt 1e-13 vs 2e-14). Usage: py -3 oldbench_stability.py <out.json> <tilt_x>"""
import os, sys, json
import numpy as np
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, r"d:/Claude-Code-R/Claude-SpinDynamics/build/windows-msvc-cuda/python")
import micromag as mm

def make(n, demag, dt, T):
    g = mm.StructuredGrid(n, n, 1, 2e-9, 2e-9, 1e-9)
    c = mm.BatchedLLGConfig()
    c.Ms, c.alpha, c.A, c.K1 = 1.0e6, 0.01, 1.5e-11, 8.0e5
    c.easy = mm.Vec3(0, 0, 1); c.p = mm.Vec3(0, 0, 1)
    c.H_ext = mm.Vec3(0, 0, -1e4)
    b = mm.BatchedLLGGPU(4, g, c, dt, seed=1)
    b.set_J([0.0] * 4); b.set_T([T] * 4)
    if demag:
        b.enable_demag()
    b.set_uniform(TILT, 0.0, 1.0)
    return b

TILT=float(sys.argv[2])
out = {}
for (n, demag, T) in [(16, True, 0.0), (16, True, 300.0)]:
    for dt in (1e-13, 2e-14):
        b = make(n, demag, dt, T)
        row = []
        for k in range(4):
            b.run(100)
            a = np.array(b.get_avg_m()).reshape(4, 3)
            row.append(float(np.mean(np.linalg.norm(a, axis=1))))
        key = f"n={n} demag={demag} T={T} dt={dt}"
        out[key] = row
        print(key, "|<m>| after 100,200,300,400 steps:", [round(x, 4) for x in row])
json.dump(out, open(sys.argv[1], "w"), indent=1)
