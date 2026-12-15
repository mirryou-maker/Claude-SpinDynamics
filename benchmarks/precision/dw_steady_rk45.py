"""Adaptive-step control for dw_steady.py (review item: mumax3's adaptive deficit).

Same wall, fields and windows as dw_steady.py, but integrated with Claude-SD's
adaptive Dormand-Prince RK45IntegratorGPU instead of fixed-step RK4, for both
relaxation and the driven runs (as mumax3's default solver does).
Tolerance: atol = DW_ATOL (default 1e-5, mumax3's default MaxErr), rtol = DW_RTOL
(default 0). Claude-SD uses an RMS error norm, mumax3 a maximum norm, so equal
tolerances do not give equal steps; the mean step is recorded.
Question: does an adaptive float64 run reproduce the float64 RK4 velocity
(then mumax3's deficit is not caused by adaptive stepping itself), and does a
float32 adaptive run show a deficit like mumax3's?

Original description of the study (dw_steady.py) follows.

float32 vs float64: steady field-driven motion of a DMI-stabilised Neel wall.

Redesign (2026-11-27) of dw_slow_drift.py, whose Bloch wall in a 32-nm strip
was an unstable equilibrium: it measured a transient, not a velocity.

Hypothesis (written before running): for slow steady wall motion the per-step
change of m is far below float32 round-off, so float32 builds may misestimate
the low-field mobility that float64 resolves.
Validity gates (float64, checked before any precision comparison):
  G1  x(t) is linear: the quadratic term contributes < 2 % of the displacement
      over the window;
  G2  the wall moves in the field-favoured direction (-x for H along -z);
  G3  v/H agrees with the 1-D steady mobility gamma*mu0*Delta/alpha within 10 %;
  G4  the wall stays Neel (|<m_x>| >> |<m_y>| in the wall) throughout.
Falsification: if float32 agrees with float64 within 1 % at every field, the
"float64 is needed" claim is dropped from the manuscript.

Problem: PMA strip 256 x 32 x 1 nm, dx = 0.5 nm, interfacial DMI D = 1.5 mJ/m^2
(< D_c = 4 sqrt(A K_eff)/pi = 3.6 mJ/m^2), demag, field along -z.

Usage: py -3.13 benchmarks/precision/dw_steady_rk45.py <build_dir> <out.json>
Env: DW_FIELDS, DW_T (measure window), DW_TSET (settle), DW_TRELAX, DW_COMP,
     DW_D, DW_NEEL_SIGN (+1/-1 initial chirality).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
build = Path(sys.argv[1])
out_path = Path(sys.argv[2])
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, str((ROOT / build / "python").resolve()))
import micromag as mm  # noqa: E402

PREC = "f32" if mm.gpu_float32() else "f64"

MS, AEX, KU, ALPHA = 1.1e6, 1.6e-11, 1.25e6, 0.3
DMI = float(os.environ.get("DW_D", "1.5e-3"))
MU0 = 4e-7 * np.pi
GAMMA0 = 1.76e11                      # rad/(T s), as in the code (types.hpp)
KEFF = KU - 0.5 * MU0 * MS**2
DELTA = np.sqrt(AEX / KEFF)
MOB_1D = GAMMA0 * MU0 * DELTA / ALPHA  # m/s per A/m

FIELDS_APM = [float(x) for x in os.environ.get(
    "DW_FIELDS", "1,3,10,30,100,300,1000,3000").split(",")]
DX = float(os.environ.get("DW_DX", "0.5e-9"))
DT = float(os.environ.get("DW_DT", "1e-14"))
T_RUN = float(os.environ.get("DW_T", "1.0e-9"))
T_SET = float(os.environ.get("DW_TSET", "0.5e-9"))
T_RELAX = float(os.environ.get("DW_TRELAX", "1.0e-9"))
COMP = os.environ.get("DW_COMP", "0") == "1"
SIGN = float(os.environ.get("DW_NEEL_SIGN", "-1"))  # -1 = stable chirality for D>0 (all published runs)
LX, LY, LZ = 256e-9, 32e-9, 1e-9
N_SAMPLES = 21


def make_state(grid, nx, ny):
    m = np.zeros((1, ny, nx, 3))
    x = (np.arange(nx) + 0.5) * DX - LX / 2
    th = 2 * np.arctan(np.exp(x / DELTA))
    m[0, :, :, 0] = SIGN * np.sin(th)[None, :]   # Neel wall (m_x in the wall)
    m[0, :, :, 2] = np.cos(th)[None, :]
    f = mm.VectorField3D(grid)
    mm.from_numpy(f, m)
    return f


def wall_diag(a):
    """Wall position [m] from <m_z>; wall <m_x>, <m_y> weighted by 1-m_z^2."""
    mz = a[..., 2].mean(axis=(0, 1))
    x0 = (mz.sum() * DX + LX) / 2.0
    w = 1.0 - a[..., 2] ** 2
    return x0, float((a[..., 0] * w).sum() / w.sum()), float((a[..., 1] * w).sum() / w.sum())


def build_sim():
    nx, ny = round(LX / DX), round(LY / DX)
    grid = mm.StructuredGrid(nx, ny, 1, DX, DX, LZ)
    mat = mm.Material()
    mat.Ms, mat.A_exchange, mat.K_uniaxial, mat.alpha = MS, AEX, KU, ALPHA
    mat.easy_axis = mm.Vec3(0, 0, 1)
    demag = mm.DemagFieldGPU(grid)
    fields = mm.FieldSumGPU()
    exch = mm.ExchangeFieldGPU(grid, mm.BoundaryCondition.Neumann)
    ani = mm.UniaxialAnisotropyFieldGPU(grid)
    dmi = mm.InterfacialDMIFieldGPU(grid, DMI)
    zee = mm.ZeemanFieldGPU(grid, mm.Vec3(0, 0, 0))
    for f in (exch, ani, dmi, zee):
        fields.add(f)
    return grid, mat, demag, fields, zee, nx, ny


ATOL = float(os.environ.get("DW_ATOL", "1e-5"))
RTOL = float(os.environ.get("DW_RTOL", "0"))


def new_integ(grid, m):
    o = mm.RK45GPUOptions()
    o.atol, o.rtol, o.dt_init = ATOL, RTOL, DT
    integ = mm.RK45IntegratorGPU(grid, o)
    integ.upload(m)
    return _Adaptive(integ)


class _Adaptive:
    """RK45IntegratorGPU plus elapsed time and accepted-step count."""

    def __init__(self, integ):
        self.integ, self.t, self.nacc = integ, 0.0, 0

    def __getattr__(self, name):
        return getattr(self.integ, name)


def advance(rk, mat, demag, fields, t_end):
    """Step until rk.t reaches t_end exactly (last trial step clipped)."""
    while rk.t < t_end * (1 - 1e-12):
        if rk.t + rk.dt_current > t_end:
            rk.integ.dt_current = t_end - rk.t
        rk.t += rk.integ.step(mat, demag, fields)
        rk.nacc += 1


def relaxed_state():
    grid, mat, demag, fields, zee, nx, ny = build_sim()
    m = make_state(grid, nx, ny)
    rk = new_integ(grid, m)
    advance(rk, mat, demag, fields, T_RELAX)
    rk.download(m)
    a = mm.to_numpy(m)
    return a, wall_diag(a)


def run(H, m_relaxed):
    grid, mat, demag, fields, zee, nx, ny = build_sim()
    zee.H_ext = mm.Vec3(0, 0, -H)
    m = mm.VectorField3D(grid)
    mm.from_numpy(m, m_relaxed)
    rk = new_integ(grid, m)
    advance(rk, mat, demag, fields, T_SET)
    n_set = rk.nacc
    chunk_t = T_RUN / (N_SAMPLES - 1)
    ts, xs, mxs, mys = [], [], [], []
    t0 = time.perf_counter()
    for k in range(N_SAMPLES):
        if k:
            advance(rk, mat, demag, fields, T_SET + k * chunk_t)
        rk.download(m)
        x0, mx, my = wall_diag(mm.to_numpy(m))
        ts.append(rk.t - T_SET); xs.append(x0); mxs.append(mx); mys.append(my)
    wall = time.perf_counter() - t0
    ts, xs = np.array(ts), np.array(xs)
    v, b = np.polyfit(ts, xs, 1)
    c2, c1, c0 = np.polyfit(ts, xs, 2)
    disp = xs[-1] - xs[0]
    quad_frac = float(abs(c2) * ts[-1] ** 2 / abs(disp)) if disp != 0 else 0.0
    return {"H_Apm": H, "v_mps": float(v), "x_nm": (xs * 1e9).tolist(),
            "t_ns": (ts * 1e9).tolist(), "wall_mx": mxs, "wall_my": mys,
            "fit_resid_nm": float(np.std(xs - (v * ts + b))) * 1e9,
            "quad_frac": quad_frac, "steps": int(rk.nacc - n_set),
            "mean_dt": float(T_RUN / max(1, rk.nacc - n_set)), "rejected": int(rk.n_rejected),
            "wall_s": wall}


def main():
    res = {"integrator": "RK45IntegratorGPU", "atol": ATOL, "rtol": RTOL,
           "precision": PREC, "compensated": COMP, "dx": DX, "dt": DT,
           "t_run": T_RUN, "t_settle": T_SET, "t_relax": T_RELAX,
           "alpha": ALPHA, "Ms": MS, "A": AEX, "Ku": KU, "D": DMI,
           "Delta_nm": DELTA * 1e9, "mob_1d": MOB_1D, "neel_sign": SIGN,
           "build": str(build), "runs": []}
    init = os.environ.get("DW_INIT")          # review M10 control: start from another build's state
    if init:
        m_rel = np.load(init).astype(float)
        diag = wall_diag(m_rel); res["init_from"] = init
    else:
        m_rel, diag = relaxed_state()
    if os.environ.get("DW_SAVE_RELAXED"):
        np.save(os.environ["DW_SAVE_RELAXED"], m_rel)
    res["relaxed_wall"] = {"x_nm": diag[0] * 1e9, "mx": diag[1], "my": diag[2]}
    print(f"{PREC} relaxed wall x={diag[0]*1e9:.3f} nm <mx>={diag[1]:+.3f} <my>={diag[2]:+.3f}",
          flush=True)
    for H in [0.0] + FIELDS_APM:
        r = run(H, m_rel)
        res["runs"].append(r)
        mob = r["v_mps"] / H if H else float("nan")
        print(f"{PREC}{'+comp' if COMP else ''} H={H:7.1f}  v={r['v_mps']:+.5e} m/s  "
              f"v/H/mob1d={mob/MOB_1D:+.4f}  quad={r['quad_frac']:.3f}  "
              f"mx={r['wall_mx'][-1]:+.3f} my={r['wall_my'][-1]:+.3f}  ({r['wall_s']:.0f}s)",
              flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
