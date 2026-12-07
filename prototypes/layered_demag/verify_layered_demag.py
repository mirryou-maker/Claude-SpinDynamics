"""
Verification of Method A (z-non-uniform layer thickness) — see layered_demag.py.

T1  equal thickness           -> must equal Claude-SD DemagField (uniform grid) to round-off
T2  unequal thickness         -> must equal the sub-layer average of a fine uniform grid
                                  whose sub-layers carry identical m (exact identity)
T3  uniformly magnetised prism -> volume-averaged N vs Aharoni (1998) closed form, trace = 1
T4  reciprocity / symmetry    -> V_k N^{kl}(r) = V_l N^{lk}(-r)^T, energy symmetric
T5  exchange on graded z mesh -> 1D domain wall vs analytic profile, convergence order
T6  cost                      -> FFT work: layered vs commensurate fine grid

Run:  python verify_layered_demag.py   (needs the CPU micromag module for T1/T2)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from layered_demag import LayeredDemag, pair_tensor  # noqa: E402

MU0 = 4e-7 * np.pi
NM = 1e-9
Ms = 8.0e5
rng = np.random.default_rng(20261130)
results = {}


def load_cs():
    cand = os.environ.get("CSD_PYMOD", os.path.join(ROOT, "build", "windows-msvc", "python"))
    sys.path.insert(0, cand)
    import micromag as mm  # noqa: E402
    return mm


def cs_demag_field(mm, m_np, dx, dy, dz):
    """Claude-SD CPU DemagField on a uniform grid. m_np: (nz,ny,nx,3) unit vectors."""
    nz, ny, nx, _ = m_np.shape
    g = mm.StructuredGrid(nx, ny, nz, dx, dy, dz)
    m = mm.VectorField3D(g); mm.from_numpy(m, m_np)
    H = mm.VectorField3D(g); H.set_uniform(mm.Vec3(0.0, 0.0, 0.0))
    mat = mm.Material(); mat.Ms = Ms
    d = mm.DemagField(g)
    d.accumulate(m, mat, H)
    return mm.to_numpy(H)


def random_unit(shape):
    v = rng.normal(size=shape + (3,))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rel_err(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# ---------------------------------------------------------------- T1
def t1(mm):
    nx, ny, nz, dx, dy, dz = 12, 9, 4, 3 * NM, 2 * NM, 1.5 * NM
    m = random_unit((nz, ny, nx))
    H_ref = cs_demag_field(mm, m, dx, dy, dz)
    H_lay = LayeredDemag(nx, ny, dx, dy, [dz] * nz).field(Ms * m)
    e = rel_err(H_lay, H_ref)
    results["T1_equal_thickness_vs_DemagField"] = {"grid": [nx, ny, nz], "max_rel_err": e, "pass": e < 1e-9}
    return e


# ---------------------------------------------------------------- T2
def t2(mm, sub=(1, 3, 2, 1), h=0.8 * NM, nx=10, ny=8, dx=2.5 * NM, dy=2.5 * NM, tag="T2"):
    """Layers of thickness sub[k]*h; fine uniform grid of sum(sub) sub-layers of thickness h."""
    t = [s * h for s in sub]
    m_layer = random_unit((len(sub), ny, nx))
    m_fine = np.concatenate([np.repeat(m_layer[k:k + 1], s, axis=0) for k, s in enumerate(sub)])
    H_fine = cs_demag_field(mm, m_fine, dx, dy, h)
    # sub-layer average -> layer cell average (exact: averaging is linear)
    edges = np.concatenate([[0], np.cumsum(sub)])
    H_avg = np.stack([H_fine[edges[k]:edges[k + 1]].mean(axis=0) for k in range(len(sub))])
    lay = LayeredDemag(nx, ny, dx, dy, t)
    H_lay = lay.field(Ms * m_layer)
    e = rel_err(H_lay, H_avg)
    # energy identity
    E_lay = lay.energy(Ms * m_layer)
    E_fine = -0.5 * MU0 * np.sum(dx * dy * h * Ms * np.sum(m_fine * H_fine, axis=-1))
    eE = abs(E_lay - E_fine) / abs(E_fine)
    results[f"{tag}_unequal_vs_fine_subdivision"] = {
        "layers_units_of_h": list(sub), "h_nm": h / NM, "grid_inplane": [nx, ny],
        "max_rel_err_field": e, "rel_err_energy": eE, "pass": e < 1e-9 and eE < 1e-9}
    return e, eE


# ---------------------------------------------------------------- T3
def aharoni_Nz(a, b, c):
    """Aharoni, J. Appl. Phys. 83, 3432 (1998), eq. (1): prism 2a x 2b x 2c, D_z."""
    r = np.sqrt(a * a + b * b + c * c)
    ab, bc, ac = np.sqrt(a * a + b * b), np.sqrt(b * b + c * c), np.sqrt(a * a + c * c)
    v = ((b * b - c * c) / (2 * b * c) * np.log((r - a) / (r + a))
         + (a * a - c * c) / (2 * a * c) * np.log((r - b) / (r + b))
         + b / (2 * c) * np.log((ab + a) / (ab - a))
         + a / (2 * c) * np.log((ab + b) / (ab - b))
         + c / (2 * a) * np.log((bc - b) / (bc + b))
         + c / (2 * b) * np.log((ac - a) / (ac + a))
         + 2 * np.arctan(a * b / (c * r))
         + (a ** 3 + b ** 3 - 2 * c ** 3) / (3 * a * b * c)
         + (a * a + b * b - 2 * c * c) / (3 * a * b * c) * r
         + c / (a * b) * (ac + bc)
         - (ab ** 3 + bc ** 3 + ac ** 3) / (3 * a * b * c))
    return v / np.pi


def t3():
    out = {}
    cube = aharoni_Nz(1.0, 1.0, 1.0)
    out["aharoni_cube_Nz"] = cube
    nx, ny, dx, dy = 8, 6, 5 * NM, 4 * NM
    t = np.array([0.7, 2.1, 1.4, 3.5]) * NM          # non-uniform stack
    lay = LayeredDemag(nx, ny, dx, dy, t)
    Lx, Ly, Lz = nx * dx, ny * dy, t.sum()
    dV = dx * dy * t[:, None, None]
    N_num = []
    for c in range(3):
        M = np.zeros((len(t), ny, nx, 3)); M[..., c] = Ms
        H = lay.field(M)
        N_num.append(-np.sum(dV * H[..., c]) / (Ms * dV.sum() * nx * ny))   # dV is (nz,1,1)
    # Aharoni: permute axes so that the requested axis is "z"
    a, b, c = Lx / 2, Ly / 2, Lz / 2
    N_exact = [aharoni_Nz(b, c, a), aharoni_Nz(c, a, b), aharoni_Nz(a, b, c)]
    errs = [abs(N_num[i] - N_exact[i]) for i in range(3)]
    out.update({"N_layered": N_num, "N_aharoni": N_exact, "abs_err": errs,
                "trace_layered": float(sum(N_num)), "pass": abs(cube - 1 / 3) < 1e-12 and max(errs) < 1e-10
                and abs(sum(N_num) - 1) < 1e-10})
    results["T3_prism_vs_Aharoni"] = out
    return out


# ---------------------------------------------------------------- T4
def t4():
    dx, dy, tk, tl = 2 * NM, 3 * NM, 0.9 * NM, 2.7 * NM
    X = np.array([-3, -1, 0, 2, 5]) * dx
    Y = np.array([-2, 0, 1, 4, 3]) * dy
    Z = 1.3 * NM   # lower-corner offset target - source
    Nkl = pair_tensor(X, Y, Z, dx, dx, dy, dy, tk, tl)
    Nlk = pair_tensor(-X, -Y, -Z, dx, dx, dy, dy, tl, tk)
    Vk, Vl = dx * dy * tk, dx * dy * tl
    err = max(float(np.max(np.abs(Vk * Nkl[c] - Vl * Nlk[c]))) / float(np.max(np.abs(Vk * Nkl["zz"])))
              for c in Nkl)
    results["T4_reciprocity"] = {"max_rel_err": err, "pass": err < 1e-9}
    return err


# ---------------------------------------------------------------- T5
def dw_solve(t, A=1.3e-11, K=5e5):
    """1D wall along z, easy axis x, m=(cos th, sin th, 0); discrete energy with the
    graded-mesh exchange E = sum_faces A*(2-2cos dth)/h_face + sum_k K sin^2 th_k t_k.
    End cells pinned at th=0 / pi.  Returns z-centres, th, energy per area."""
    from scipy.optimize import minimize
    t = np.asarray(t)
    zc = np.cumsum(t) - t / 2
    zc -= 0.5 * (zc[0] + zc[-1])
    hf = 0.5 * (t[1:] + t[:-1])
    D = np.sqrt(A / K)
    th0 = 2 * np.arctan(np.exp(zc / D)) + 0.05 * np.sin(zc / D)

    def E(free):
        th = np.concatenate([[0.0], free, [np.pi]])
        d = np.diff(th)
        e = np.sum(A * (2 - 2 * np.cos(d)) / hf) + np.sum(K * np.sin(th) ** 2 * t)
        g = np.zeros_like(th)
        s = A * 2 * np.sin(d) / hf
        g[:-1] -= s; g[1:] += s
        g += K * np.sin(2 * th) * t
        return e, g[1:-1]

    r = minimize(E, th0[1:-1], jac=True, method="L-BFGS-B", options={"gtol": 1e-14, "ftol": 1e-16, "maxiter": 20000})
    th = np.concatenate([[0.0], r.x, [np.pi]])
    return zc, th, r.fun, D


def t5():
    A, K = 1.3e-11, 5e5
    D = np.sqrt(A / K)
    L = 24 * D
    sigma = 4 * np.sqrt(A * K)
    rows = []
    for n in (64, 128, 256, 512):
        meshes = {
            "uniform": np.full(n, L / n),
            # alternating 1:3 jumps everywhere (worst-case grading discontinuities)
            "alt_1to3": np.tile([1.0, 3.0], n // 2) * (L / (2 * n)),
            # smooth geometric grading: fine at the wall centre, x1.04 growth outward
            "graded": None,
        }
        half = n // 2
        g = 1.0 + 2.6 / half
        w = g ** np.arange(half)
        w = np.concatenate([w[::-1], w])
        meshes["graded"] = w / w.sum() * L
        for name, t in meshes.items():
            zc, th, Ef, _ = dw_solve(t, A, K)
            exact = 2 * np.arctan(np.exp(zc / D))
            err = float(np.max(np.abs(th - exact)))
            rows.append({"n": n, "mesh": name, "dz_min_nm": float(t.min() / NM),
                         "dz_max_nm": float(t.max() / NM), "max_theta_err": err,
                         "wall_energy_rel_err": float(abs(Ef - sigma) / sigma)})
    # observed order between successive n
    for name in ("uniform", "alt_1to3", "graded"):
        rs = [r for r in rows if r["mesh"] == name]
        for a, b in zip(rs, rs[1:]):
            b["order_theta"] = float(np.log2(a["max_theta_err"] / b["max_theta_err"]))
            b["order_energy"] = float(np.log2(a["wall_energy_rel_err"] / b["wall_energy_rel_err"]))
    results["T5_exchange_graded_DW"] = rows
    return rows


# ---------------------------------------------------------------- T6
def t6(mm):
    """Timing of the reference numpy implementations only indicates scaling; the
    production cost is counted in FFTs: layered = 3*nz forward + 3*nz inverse 2D FFTs of
    (2nx x 2ny) and nz^2 3x3 complex multiply-adds; uniform = 6 3D FFTs of 2nx x 2ny x 2nz_f."""
    nx = ny = 64
    rows = []
    for sub in ([1, 3], [1, 4, 1], [2, 1, 8, 1, 2]):
        nz, nzf = len(sub), sum(sub)
        P = 4 * nx * ny
        flops_lay = 6 * nz * 5 * P * np.log2(P) + nz * nz * 9 * 8 * P / 2
        P3 = P * 2 * nzf
        flops_uni = 6 * 5 * P3 * np.log2(P3) + 6 * 8 * P3 / 2
        rows.append({"layers": sub, "nz_layered": nz, "nz_fine_uniform": nzf,
                     "est_flops_ratio_uniform_over_layered": float(flops_uni / flops_lay),
                     "memory_ratio_kernel_uniform_over_layered": float(6 * P3 / 2 / (6 * nz * (nz + 1) / 2 * P / 2))})
    results["T6_cost_model"] = rows
    return rows


if __name__ == "__main__":
    t0 = time.time()
    mm = load_cs()
    print("T1 equal-thickness vs DemagField   max rel err = %.2e" % t1(mm))
    e, eE = t2(mm)
    print("T2 unequal vs fine subdivision     field %.2e  energy %.2e" % (e, eE))
    e, eE = t2(mm, sub=(5, 1, 2), h=0.6 * NM, nx=7, ny=11, dx=3 * NM, dy=1.5 * NM, tag="T2b")
    print("T2b (5,1,2) anisotropic cells      field %.2e  energy %.2e" % (e, eE))
    o = t3()
    print("T3 Aharoni cube Nz = %.15f ; prism abs err = %s ; trace = %.15f"
          % (o["aharoni_cube_Nz"], ["%.1e" % x for x in o["abs_err"]], o["trace_layered"]))
    print("T4 reciprocity max rel err = %.2e" % t4())
    for r in t5():
        print("T5 n=%4d %-9s dz %.3f-%.3f nm  th_err %.2e  E_err %.2e  order %s / %s"
              % (r["n"], r["mesh"], r["dz_min_nm"], r["dz_max_nm"], r["max_theta_err"],
                 r["wall_energy_rel_err"], r.get("order_theta", "-") if "order_theta" not in r else "%.2f" % r["order_theta"],
                 "-" if "order_energy" not in r else "%.2f" % r["order_energy"]))
    for r in t6(mm):
        print("T6", r)
    results["elapsed_s"] = time.time() - t0
    with open(os.path.join(HERE, "verify_results.json"), "w") as f:
        json.dump(results, f, indent=1, default=float)
    print("saved verify_results.json  (%.1f s)" % results["elapsed_s"])
