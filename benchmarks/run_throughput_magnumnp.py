"""magnum.np throughput runner (PyTorch backend), same scenarios as the other runners.

Reviewer request (JPhysD-144572, R2-3): add magnum.np to the cross-code benchmark.
magnum.np's integrators are adaptive (RKF45/RKF56/Heun), so the method-independent
unit of work is timed directly: one LLG right-hand-side evaluation
(demag + exchange + Zeeman + LLG torque), i.e. ms per FIELD-EVAL, the same unit
reported for mumax+ (DormandPrince fixed-dt, 6 evals/step) and Claude-SD.
Precision is selected with torch.set_default_dtype (magnum.np's documented switch).

Usage:
  D:/dev-cache/venvs/magnumnp/Scripts/python.exe benchmarks/run_throughput_magnumnp.py f32 [S1 S2 S3 S5]
  D:/dev-cache/venvs/magnumnp/Scripts/python.exe benchmarks/run_throughput_magnumnp.py f64 [...]
"""
import pathlib
import statistics
import sys
import time

import torch

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE / "results"))
import results_io as rio  # noqa: E402

PREC = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("f32", "f64") else "f32"

import magnumnp as mnp  # noqa: E402
from magnumnp import (Mesh, State, DemagField, ExchangeField,  # noqa: E402
                      ExternalField, LLGSolver)

# magnum.np's __init__ sets torch's default dtype to float64; the documented
# precision switch must therefore come AFTER the import.
torch.set_default_dtype(torch.float32 if PREC == "f32" else torch.float64)

SCENARIOS = {
    "S1": (128, 128,  4, "3D"),
    "S2": (200,  50,  1, "2D"),
    "S3": (300, 300,  6, "3D"),
    "S5": (500, 500, 10, "3D"),
}
REPEATS = 5


def eval_counts(cells):
    if cells < 50_000:    return 50, 500
    if cells < 300_000:   return 20, 200
    if cells < 1_000_000: return 10, 60
    return 5, 20


def bench(nx, ny, nz):
    dx = 3.0e-9
    mesh = Mesh((nx, ny, nz), (dx, dx, dx))
    state = State(mesh)
    assert state.dtype == (torch.float32 if PREC == "f32" else torch.float64), state.dtype
    state.material = {"Ms": 8e5, "A": 13e-12, "alpha": 0.02}
    m = state.Constant([1.0, 0.1, 0.0])
    m /= torch.linalg.norm(m, dim=-1, keepdim=True)
    state.m = m
    mu0 = 4e-7 * 3.141592653589793
    terms = [DemagField(), ExchangeField(), ExternalField([0.0, 0.0, 0.05 / mu0])]
    llg = LLGSolver(terms)

    x = state.m.clone()
    nwarm, n = eval_counts(nx * ny * nz)
    for _ in range(nwarm):
        llg.dm(state.t, x, state)
    torch.cuda.synchronize()
    ms = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for _ in range(n):
            llg.dm(state.t, x, state)
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) / n * 1e3)
    med = statistics.median(ms)
    srt = sorted(ms)
    iqr = srt[(3 * len(srt)) // 4] - srt[len(srt) // 4]
    return med, iqr


if __name__ == "__main__":
    want = [s.upper() for s in sys.argv[2:]] or list(SCENARIOS)
    ver = getattr(mnp, "__version__", "?")
    print(f"magnum.np {ver}  torch {torch.__version__}  precision={PREC}  "
          f"GPU={torch.cuda.get_device_name(0)}")
    print(f"{'scenario':<8}{'cells':>10}{'ms/eval':>10}{'IQR':>9}")
    for sid in want:
        if sid not in SCENARIOS:
            continue
        nx, ny, nz, dim = SCENARIOS[sid]
        try:
            med, iqr = bench(nx, ny, nz)
        except Exception as e:  # noqa: BLE001
            print(f"{sid:<8}{nx*ny*nz:>10}   FAILED {str(e)[:60]}")
            continue
        # integrator "RHS-eval": ms_step stores ms per single RHS evaluation.
        rio.append(rio.make_record(
            f"{sid}_throughput", "magnum.np", PREC, "RHS-eval", dim, nx * ny * nz,
            ms_step=med, metric="throughput", repeats=REPEATS, ms_step_iqr=iqr,
            notes=f"magnum.np {ver}, torch {torch.__version__}; ms per LLG RHS eval "
                  "(demag+exchange+Zeeman+torque); 1 eval per 'step'; "
                  + ("torch.compile inactive (Windows: no triton) -> eager"
                     if sys.platform == "win32" else "torch.compile (inductor) active")))
        print(f"{sid:<8}{nx*ny*nz:>10}{med:>10.3f}{iqr:>9.3f}", flush=True)
    print(f"\nappended to {rio.STORE}")
