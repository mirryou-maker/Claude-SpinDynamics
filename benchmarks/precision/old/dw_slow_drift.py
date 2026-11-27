"""float32 vs float64: field-driven domain-wall drift at low velocity.

Hypothesis (written before running): with a stability-limited explicit time
step dt, the per-step change of m in the wall is ~ v*dt/Delta. When that is
comparable to the float32 unit round-off (6e-8) the update is partly or fully
rounded away, so the float32 build under-estimates (or freezes) slow wall
motion that the float64 build resolves.
Falsification: if v_f32 agrees with v_f64 to within 1% at every field, the
"float64 is needed" claim is dropped from the manuscript.

Problem (no closed form): PMA strip with demag, Bloch wall at the centre,
driven by a small field along -z. Same code, same dt, only the GPU build
precision differs. The wall position is the m_z integral.

Usage: py -3.13 benchmarks/precision/dw_slow_drift.py <build_dir> <out.json>
       build_dir e.g. build/windows-msvc-cuda (f64) or build/windows-msvc-cuda-f32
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

# --- material: Co/Pt-like PMA film -------------------------------------------
MS, AEX, KU, ALPHA = 1.1e6, 1.6e-11, 1.25e6, 0.3
MU0 = 4e-7 * np.pi
KEFF = KU - 0.5 * MU0 * MS**2
DELTA = np.sqrt(AEX / KEFF)

FIELDS_APM = [float(x) for x in os.environ.get(
    "DW_FIELDS", "3,10,30,100,300,1000,3000").split(",")]
DX = float(os.environ.get("DW_DX", "0.5e-9"))
DT = float(os.environ.get("DW_DT", "1e-14"))
T_RUN = float(os.environ.get("DW_T", "0.2e-9"))
LX, LY, LZ = 256e-9, 32e-9, 1e-9


def make_state(grid, nx, ny):
    m = np.zeros((1, ny, nx, 3))
    x = (np.arange(nx) + 0.5) * DX - LX / 2
    th = 2 * np.arctan(np.exp(x / DELTA))
    m[0, :, :, 1] = np.sin(th)[None, :]       # Bloch wall (m_y in the wall)
    m[0, :, :, 2] = np.cos(th)[None, :]
    f = mm.VectorField3D(grid)
    mm.from_numpy(f, m)
    return f


def wall_pos(field):
    a = mm.to_numpy(field)
    mz = a[..., 2].mean(axis=(0, 1))          # average over y, z
    return (mz.sum() * DX + LX) / 2.0          # +1 left, -1 right


def build_sim():
    nx, ny, nz = round(LX / DX), round(LY / DX), 1
    grid = mm.StructuredGrid(nx, ny, nz, DX, DX, LZ)
    mat = mm.Material()
    mat.Ms, mat.A_exchange, mat.K_uniaxial, mat.alpha = MS, AEX, KU, ALPHA
    mat.easy_axis = mm.Vec3(0, 0, 1)
    demag = mm.DemagFieldGPU(grid)
    fields = mm.FieldSumGPU()
    exch = mm.ExchangeFieldGPU(grid, mm.BoundaryCondition.Neumann)
    ani = mm.UniaxialAnisotropyFieldGPU(grid)
    zee = mm.ZeemanFieldGPU(grid, mm.Vec3(0, 0, 0))
    for f in (exch, ani, zee):
        fields.add(f)
    return grid, mat, demag, fields, zee, nx, ny


T_RELAX = float(os.environ.get("DW_TRELAX", "1.0e-9"))
COMP = os.environ.get("DW_COMP", "0") == "1"   # compensated state update
N_SAMPLES = 21


def relaxed_state():
    """Relax the wall at H = 0 with the same build (no field-driven motion)."""
    grid, mat, demag, fields, zee, nx, ny = build_sim()
    m = make_state(grid, nx, ny)
    rk = mm.RK4IntegratorGPU(grid, DT)
    rk.compensated = COMP
    rk.upload(m)
    for _ in range(int(T_RELAX / DT)):
        rk.step(mat, demag, fields)
    rk.download(m)
    return mm.to_numpy(m)


def run(H, m_relaxed):
    grid, mat, demag, fields, zee, nx, ny = build_sim()
    zee.H_ext = mm.Vec3(0, 0, -H)
    m = mm.VectorField3D(grid)
    mm.from_numpy(m, m_relaxed)
    rk = mm.RK4IntegratorGPU(grid, DT)
    rk.compensated = COMP
    rk.invalidate_graph()
    rk.upload(m)
    for _ in range(int(0.05e-9 / DT)):          # let the wall reach steady drift
        rk.step(mat, demag, fields)
    n_total = int(T_RUN / DT)
    chunk = n_total // (N_SAMPLES - 1)
    ts, xs = [], []
    t0 = time.perf_counter()
    for k in range(N_SAMPLES):
        if k:
            for _ in range(chunk):
                rk.step(mat, demag, fields)
        rk.download(m)
        ts.append(k * chunk * DT)
        xs.append(wall_pos(m))
    wall = time.perf_counter() - t0
    ts, xs = np.array(ts), np.array(xs)
    v, b = np.polyfit(ts, xs, 1)
    resid = float(np.std(xs - (v * ts + b)))
    return {"H_Apm": H, "v_mps": float(v), "x_nm": (xs * 1e9).tolist(),
            "t_ns": (ts * 1e9).tolist(), "fit_resid_nm": resid * 1e9,
            "steps": int(chunk * (N_SAMPLES - 1)), "wall_s": wall}


def main():
    res = {"precision": PREC, "compensated": COMP, "dx": DX, "dt": DT, "t_run": T_RUN, "alpha": ALPHA,
           "Ms": MS, "A": AEX, "Ku": KU, "Delta_nm": DELTA * 1e9,
           "build": str(build), "runs": []}
    m_rel = relaxed_state()
    res["t_relax"] = T_RELAX
    for H in [0.0] + FIELDS_APM:
        r = run(H, m_rel)
        res["runs"].append(r)
        print(f"{PREC}{'+comp' if COMP else ''} H={H:8.1f} A/m  v={r['v_mps']:+.5e} m/s  ({r['wall_s']:.1f} s)",
              flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
