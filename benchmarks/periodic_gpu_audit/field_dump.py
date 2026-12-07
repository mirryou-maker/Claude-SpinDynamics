"""Periodic-GPU demag audit, part 2: field-level comparison (one build per process).

Computes H_demag for a set of grids x magnetisation states with BOTH
DemagFieldPeriodic (CPU) and DemagFieldPeriodicGPU from ONE build, and saves
them to <out>.npz. Run once with the v1.1.0 build (main checkout) and once with
the fixed build (Claude-SD-layered, c303684); compare with field_compare.py.

  python field_dump.py --root D:/Claude-Code-R/Claude-SpinDynamics --out field_v110
  python field_dump.py --root D:/Claude-Code-R/Claude-SD-layered   --out field_fixed
"""
import argparse, os, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.root)
from micromag_locate import add_micromag_to_path  # noqa: E402
where = add_micromag_to_path(prefer="gpu", root=a.root)
import micromag as mm  # noqa: E402
print("micromag from", where, " cuda:", mm.cuda_available())
print("MICROMAG_DEMAG_FAR_FIELD_RHO =", os.environ.get("MICROMAG_DEMAG_FAR_FIELD_RHO"))

GRIDS = [
    ("film32x32x1_c5",   32, 32, 1, 5e-9, 5e-9, 5e-9),
    ("film32x32x1_441",  32, 32, 1, 4e-9, 4e-9, 1e-9),
    ("film64x64x2_c5",   64, 64, 2, 5e-9, 5e-9, 5e-9),
    ("cube16x16x8_c5",   16, 16, 8, 5e-9, 5e-9, 5e-9),
    ("box16x12x6_532",   16, 12, 6, 5e-9, 3e-9, 2e-9),
    ("nb18_32x32x4_c5",  32, 32, 4, 5e-9, 5e-9, 5e-9),
    ("chain128_c5",     128, 1, 1, 5e-9, 5e-9, 5e-9),
]


def states(nx, ny, nz, dx, dy, dz):
    """Named magnetisation states, arrays (nz, ny, nx, 3), unit length."""
    rng = np.random.default_rng(1234)
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    out = {}
    r = rng.normal(size=(nz, ny, nx, 3))
    out["random"] = r
    # in-plane vortex-like (periodic-compatible angle field), small mz core
    X = (x + 0.5) / nx - 0.5; Y = (y + 0.5) / ny - 0.5
    phi = np.arctan2(Y, X) + np.pi / 2
    core = np.exp(-(X ** 2 + Y ** 2) / 0.01)
    v = np.stack([np.cos(phi), np.sin(phi), core], -1)
    out["vortex"] = v
    # in-plane stripe domains along x (m rotates in the x-y plane along x)
    th = 2 * np.pi * x / nx
    out["inplane_spiral_x"] = np.stack([np.cos(th), np.sin(th), 0 * th], -1)
    # Neel-type cycloid along x (m rotates in the x-z plane)
    out["cycloid_xz"] = np.stack([np.sin(th), 0 * th, np.cos(th)], -1)
    # spin wave: m ~ x + small z,y modulation with k along x and y
    k1 = 2 * np.pi * (2 * x / nx + 1 * y / max(ny, 1))
    out["spinwave_x"] = np.stack([np.ones_like(th), 0.05 * np.sin(k1), 0.05 * np.cos(k1)], -1)
    for k in out:
        out[k] = out[k] / np.linalg.norm(out[k], axis=-1, keepdims=True)
    return out


mat = mm.Material.permalloy()
res = {}
for gname, nx, ny, nz, dx, dy, dz in GRIDS:
    g = mm.StructuredGrid(nx, ny, nz, dx, dy, dz)
    dcpu = mm.DemagFieldPeriodic(g)
    dgpu = mm.DemagFieldPeriodicGPU(g) if mm.cuda_available() else None
    for sname, arr in states(nx, ny, nz, dx, dy, dz).items():
        m = mm.VectorField3D(g); mm.from_numpy(m, arr)
        Hc = mm.VectorField3D(g); dcpu.accumulate(m, mat, Hc)
        res[f"{gname}|{sname}|m"] = arr
        res[f"{gname}|{sname}|cpu"] = mm.to_numpy(Hc).copy()
        if dgpu is not None:
            Hg = mm.VectorField3D(g); dgpu.accumulate(m, mat, Hg)
            res[f"{gname}|{sname}|gpu"] = mm.to_numpy(Hg).copy()
    print("done", gname)
np.savez_compressed(Path(__file__).with_name(a.out + ".npz"), **res)
print("saved", a.out + ".npz", "Ms =", mat.Ms)
