"""Far-field accuracy of the uniform open-BC demag kernel: legacy pure Newell
vs the far-field switch (demag_tensor.hpp), measured against an independent
high-order Gauss reference, plus the field impact on representative grids.

Usage (CPU module of this worktree on sys.path, e.g. build/windows-msvc/python):
    python measure_farfield.py [--part kernel|field|all] [--out results.json]

Reference tensor: the 6-D box-box integral of the dipole kernel
(delta_ab/r^3 - 3 r_a r_b/r^5)/4pi reduced EXACTLY to a 3-D integral with the
per-axis box-overlap weight w(s) = |[0,a] ∩ [s,s+b]|/a (piecewise linear), then
integrated with composite Gauss–Legendre (NSUB sub-intervals x NG nodes per
linear piece) in numpy. Valid for non-touching boxes (rho >= 2 here); at rho = 2
it is cross-checked against the near-field Newell value.
"""
import argparse
import json
import sys
import time

import numpy as np

import micromag as mm

NG, NSUB = 24, 6


def ref_nodes(a, b):
    xg, wg = np.polynomial.legendre.leggauss(NG)
    br = sorted({-b, min(0.0, a - b), max(0.0, a - b), a})
    s_all, w_all = [], []
    for p, q in zip(br[:-1], br[1:]):
        if q <= p:
            continue
        edges = np.linspace(p, q, NSUB + 1)
        for lo, hi in zip(edges[:-1], edges[1:]):
            h = 0.5 * (hi - lo)
            s = lo + (xg + 1.0) * h
            ov = np.clip(np.minimum(a, s + b) - np.maximum(0.0, s), 0.0, None)
            s_all.append(s)
            w_all.append(wg * h * ov / a)
    return np.concatenate(s_all), np.concatenate(w_all)


def ref_tensor(ix, iy, iz, dx, dy, dz):
    """(xx, yy, zz, xy, xz, yz) for target box offset (ix dx, iy dy, iz dz)."""
    sx, wx = ref_nodes(dx, dx)
    sy, wy = ref_nodes(dy, dy)
    sz, wz = ref_nodes(dz, dz)
    rx = ix * dx + sx
    ry = iy * dy + sy
    out = np.zeros(6)
    # loop over z nodes to bound memory
    RX, RY = np.meshgrid(rx, ry, indexing="ij")
    WXY = np.outer(wx, wy)
    for c in range(len(sz)):
        rz = iz * dz + sz[c]
        r2 = RX * RX + RY * RY + rz * rz
        ir3 = r2 ** -1.5
        w = WXY * wz[c] * ir3
        w3 = 3.0 * w / r2
        out[0] += np.sum(w - w3 * RX * RX)
        out[1] += np.sum(w - w3 * RY * RY)
        out[2] += np.sum(w - w3 * rz * rz)
        out[3] -= np.sum(w3 * RX * RY)
        out[4] -= np.sum(w3 * RX * rz)
        out[5] -= np.sum(w3 * RY * rz)
    return out / (4.0 * np.pi)


def kernel_part():
    cells = {
        "cubic 5/5/5 nm": (5e-9, 5e-9, 5e-9),
        "SP#4 2.5/2.5/3 nm": (2.5e-9, 2.5e-9, 3e-9),
        "flat 5/5/0.3 nm": (5e-9, 5e-9, 0.3e-9),
        "tall 1/1/4 nm": (1e-9, 1e-9, 4e-9),
    }
    # (ix, iy, iz) directions: in-plane diagonal-ish and oblique
    dirs = [(1, 0, 0), (1, 1, 0), (2, 1, 1)]
    dists = [2, 4, 7, 8, 9, 16, 32, 64, 128, 256, 512]
    rows = []
    for name, (dx, dy, dz) in cells.items():
        L = max(dx, dy, dz)
        for d in dists:
            for dv in dirs:
                nrm = np.sqrt(sum(v * v for v in dv))
                # integer offset at roughly d * L centre distance
                ix, iy, iz = (int(round(d * L * v / nrm / h))
                              for v, h in zip(dv, (dx, dy, dz)))
                if (ix, iy, iz) == (0, 0, 0):
                    continue
                ref = ref_tensor(ix, iy, iz, dx, dy, dz)
                old = np.array(mm.demag_pair_tensor(ix, iy, iz, dx, dy, dz, 0.0))
                new = np.array(mm.demag_pair_tensor(ix, iy, iz, dx, dy, dz, 8.0))
                scale = np.max(np.abs(ref))
                rho = np.sqrt((ix * dx) ** 2 + (iy * dy) ** 2 + (iz * dz) ** 2) / L
                rows.append(dict(cell=name, offset=[ix, iy, iz], rho=rho,
                                 err_old=float(np.max(np.abs(old - ref)) / scale),
                                 err_new=float(np.max(np.abs(new - ref)) / scale)))
    return rows


def summarize_kernel(rows):
    print("\nPer-element error  max_c |T_c - T_ref| / max|T_ref|  (worst over directions)")
    print(f"{'cell':18s} {'rho':>6s} {'legacy Newell':>14s} {'new (switch 8)':>15s}")
    cells = sorted({r["cell"] for r in rows}, key=lambda c: [r["cell"] for r in rows].index(c))
    for c in cells:
        rr = [r for r in rows if r["cell"] == c]
        for d in sorted({round(r["rho"]) for r in rr}):
            sel = [r for r in rr if round(r["rho"]) == d]
            print(f"{c:18s} {d:6d} {max(r['err_old'] for r in sel):14.2e} "
                  f"{max(r['err_new'] for r in sel):15.2e}")


def field_case(grid, mat, m):
    out = {}
    for tag, rho in (("old", 0.0), ("new", 8.0)):
        mm.set_demag_far_field_rho(rho)
        t0 = time.time()
        dm = mm.DemagField(grid)
        tk = time.time() - t0
        assert abs(dm.far_field_rho - rho) < 1e-12
        H = mm.VectorField3D(grid)
        H.set_uniform(mm.Vec3(0, 0, 0))
        dm.accumulate(m, mat, H)
        out[tag] = mm.to_numpy(H), tk
    mm.set_demag_far_field_rho(8.0)
    Ho, Hn = out["old"][0], out["new"][0]
    d = np.max(np.abs(Hn - Ho))
    return dict(maxH=float(np.max(np.abs(Hn))), maxdH=float(d),
                rel=float(d / np.max(np.abs(Hn))),
                t_kernel_old=out["old"][1], t_kernel_new=out["new"][1])


def field_part():
    mat = mm.Material.permalloy()
    cases = [
        ("SP#4 200x50x1 (2.5,2.5,3 nm)", mm.StructuredGrid(200, 50, 1, 2.5e-9, 2.5e-9, 3e-9)),
        ("film 256x256x1 (4,4,1 nm)", mm.StructuredGrid(256, 256, 1, 4e-9, 4e-9, 1e-9)),
        ("film 512x512x1 (4,4,1 nm)", mm.StructuredGrid(512, 512, 1, 4e-9, 4e-9, 1e-9)),
        ("block 64x64x16 (2,2,2 nm)", mm.StructuredGrid(64, 64, 16, 2e-9, 2e-9, 2e-9)),
    ]
    rows = []
    for name, g in cases:
        for kind in ("uniform", "random"):
            m = mm.VectorField3D(g)
            if kind == "uniform":
                m.set_uniform(mm.Vec3(1, 0, 0))
            else:
                rng = np.random.default_rng(7)
                v = rng.normal(size=(g.nz, g.ny, g.nx, 3))
                v /= np.linalg.norm(v, axis=-1, keepdims=True)
                mm.from_numpy(m, v)
            r = field_case(g, mat, m)
            r.update(case=name, m=kind)
            rows.append(r)
            print(f"{name:28s} {kind:8s} max|H|={r['maxH']:.4e}  max|dH|={r['maxdH']:.3e}"
                  f"  rel={r['rel']:.2e}  kernel build old/new {r['t_kernel_old']:.2f}/"
                  f"{r['t_kernel_new']:.2f} s", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all")
    ap.add_argument("--out", default="farfield_results.json")
    a = ap.parse_args()
    res = {}
    if a.part in ("kernel", "all"):
        res["kernel"] = kernel_part()
        summarize_kernel(res["kernel"])
    if a.part in ("field", "all"):
        res["field"] = field_part()
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out, file=sys.stderr)
