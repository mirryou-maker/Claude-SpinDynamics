"""F2 overhead benchmark: one (tree, mode, workload) per process.
usage: python bench_f2.py <tree_root> <mode: default|hetero> <workload>"""
import json, sys, time
import numpy as np
root, mode, wl = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, root + "/build/gpu/python"); sys.path.insert(0, root + "/python")
import micromag as mm

rng = np.random.default_rng(1)


def timed(b, warm, n, reps=3):
    b.run(warm)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); b.run(n); ts.append(time.perf_counter() - t0)
    return min(ts) / n


if wl == "macro":
    R = 65536
    c = mm.BatchedMacrospinConfig()
    c.Ms, c.alpha, c.V, c.K1, c.d_free, c.P = 1.1e6, 0.01, 1.9e-24, 1e5, 1.5e-9, 0.6
    b = mm.BatchedMacrospinGPU(R, c, 1e-13, 3)
    b.set_J(list(np.linspace(1e10, 1e11, R))); b.set_T([300.0] * R)
    if mode == "hetero":
        b.set_K1(list(c.K1 * (1 + 0.05 * rng.standard_normal(R))))
        b.set_Ms(list(c.Ms * (1 + 0.02 * rng.standard_normal(R))))
        b.set_alpha(list(c.alpha * (1 + 0.1 * rng.random(R))))
    sec = timed(b, 200, 2000)
    cells = R
else:
    demag = wl.endswith("_demag")
    R = 1024
    g = mm.StructuredGrid(16, 16, 1, 2.5e-9, 2.5e-9, 1.5e-9)
    c = mm.BatchedLLGConfig()
    c.Ms, c.alpha, c.A, c.K1, c.d_free, c.P = 1.1e6, 0.01, 1.5e-11, 8.6e5, 1.5e-9, 0.6
    b = mm.BatchedLLGGPU(R, g, c, 2e-14, 3)
    if demag:
        b.enable_demag()
    b.set_J(list(np.linspace(1e10, 1e11, R))); b.set_T([300.0] * R)
    b.set_uniform(0, 0.1, 1)
    if mode == "hetero":
        b.set_K1(list(c.K1 * (1 + 0.05 * rng.standard_normal(R))))
        b.set_Ms(list(c.Ms * (1 + 0.02 * rng.standard_normal(R))))   # → Ms-scaled demag path
        b.set_alpha(list(c.alpha * (1 + 0.1 * rng.random(R))))
    sec = timed(b, 50, 300)
    cells = R * 256
print(json.dumps(dict(tree=root.rstrip("/").split("/")[-1], mode=mode, wl=wl,
                      s_per_step=sec, cell_steps_per_s=cells / sec)))
