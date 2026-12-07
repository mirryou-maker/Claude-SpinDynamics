"""Replica-batching throughput (review M4, 2026-11-28): source data for the
manuscript's batching table, which previously had no stored output.

For each physics case it times
  * batched: one object with R replicas, n steps            -> t_batch
  * loop:    one R=1 object, n steps, repeated R times       -> R * t_1
             (R sequential per-trial launches at matched total work)
and reports speedup = R * t_1 / t_batch plus the throughput at R in
{R_table, 1024} in replica*step/s (macrospin) or cell*step/s (multi-cell).
Each timing is the median of REPEATS runs after a warm-up.

Usage: python benchmarks/batching/bench_batching.py <out.json>
Run under the bench_guard lock on an idle host; the idle report is stored.
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if os.name == "nt":
    os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
    _default_py = ROOT / "build" / "windows-msvc-cuda" / "python"
else:
    _default_py = ROOT / "build" / "linux-gcc-cuda" / "python"
sys.path.insert(0, os.environ.get("CSD_PY", str(_default_py)))   # build's python dir
import micromag as mm  # noqa: E402

GPU_NAME = os.environ.get("BENCH_GPU", "RTX 5060 Ti")

REPEATS = int(os.environ.get("BENCH_REPEATS", "5"))
SCALE = float(os.environ.get("BENCH_SCALE", "1"))   # <1 only for smoke tests
DT = 1e-13
T_K = 300.0
J = 1.0e11


def macrospin(R):
    c = mm.BatchedMacrospinConfig()
    c.Ms, c.alpha, c.V, c.K1 = 1.0e6, 0.01, (40e-9) ** 2 * 2e-9, 4.0e5
    c.easy = mm.Vec3(0, 0, 1); c.p = mm.Vec3(0, 0, 1)
    c.d_free, c.P = 2e-9, 0.5
    b = mm.BatchedMacrospinGPU(R, c, DT, seed=1)
    b.set_J([J] * R); b.set_T([T_K] * R)
    b.set_state([0.0, 0.0, 1.0] * R)
    return b, 1


def multicell(R, n, demag):
    g = mm.StructuredGrid(n, n, 1, 2e-9, 2e-9, 1e-9)
    c = mm.BatchedLLGConfig()
    c.Ms, c.alpha, c.A, c.K1 = 1.0e6, 0.01, 1.5e-11, 8.0e5
    c.easy = mm.Vec3(0, 0, 1); c.p = mm.Vec3(0, 0, 1)
    c.H_ext = mm.Vec3(0, 0, -1e4)
    b = mm.BatchedLLGGPU(R, g, c, DT, seed=1)
    b.set_J([0.0] * R); b.set_T([T_K] * R)
    if demag:
        b.enable_demag()
    b.set_uniform(0.0, 0.0, 1.0)
    return b, n * n


def time_run(obj, n_steps):
    obj.run(50)                          # warm-up
    obj.get_state()                      # sync
    ts = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        obj.run(n_steps)
        obj.get_state()                  # D2H copy blocks until the GPU is done
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), ts


CASES = [
    # name, factory(R) -> (obj, cells), R_table, n_steps
    ("macrospin_stt_thermal", lambda R: macrospin(R), 256, 20000),
    ("multicell_8x8_exch_ani_zee", lambda R: multicell(R, 8, False), 64, 5000),
    ("multicell_16x16_demag", lambda R: multicell(R, 16, True), 64, 2000),
]


def main(out):
    res = {"gpu": GPU_NAME, "dt": DT, "T_K": T_K, "repeats": REPEATS,
           "version": getattr(mm, "__version__", "?"), "cases": []}
    for name, fac, R_tab, n in CASES:
        n = max(100, int(n * SCALE))
        o1, cells = fac(1)
        t1, t1s = time_run(o1, n)
        del o1
        rec = {"case": name, "cells_per_replica": cells, "n_steps": n,
               "t_R1_s": t1, "t_R1_all": t1s, "by_R": {}}
        for R in sorted({R_tab, 256, 1024}):
            oR, _ = fac(R)
            tR, tRs = time_run(oR, n)
            del oR
            rec["by_R"][str(R)] = {
                "t_batch_s": tR, "t_batch_all": tRs,
                "speedup_vs_loop": R * t1 / tR,
                "replica_step_per_s": R * n / tR,
                "cell_step_per_s": R * cells * n / tR}
            print(f"{name:30s} R={R:5d} speedup={R*t1/tR:8.1f}x  "
                  f"{R*n/tR:.3e} replica*step/s  {R*cells*n/tR:.3e} cell*step/s", flush=True)
        rec["R_table"] = R_tab
        res["cases"].append(rec)
    return res


if __name__ == "__main__":
    out = Path(sys.argv[1])
    sys.path.insert(0, r"D:/dev-cache/scripts")
    idle = None
    if os.environ.get("BENCH_NO_LOCK") != "1":
        import bench_guard
        with bench_guard.bench_lock("local", purpose="M4 batching table") as idle:
            res = main(out)
    else:
        res = main(out)
    res["idle_report"] = idle if isinstance(idle, (dict, list, str, type(None))) else str(idle)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", out)
