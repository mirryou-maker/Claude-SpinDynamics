"""Claude-SD timing: batched R replicas vs single-replica (sequential and K
concurrent processes).  Run under the bench_guard lock (see run_timing.sh).

  python bench_csd.py batched  <out.json>          # R sweep incl. R=1
  python bench_csd.py concurrent <out.json> <tag>  # K sweep, R=1 per process
                                                    # (tag = "nomps" | "mps": the
                                                    #  MPS daemon is started by the
                                                    #  caller; only recorded here)
Env: CSD_PY (module dir; double or float32 build), BENCH_REPEATS (5),
     CASES (comma list of 'macro',8,16,...), K_LIST, R_LIST.

Throughput unit: replica*steps/s (one replica = one free layer of n x n cells).
Timing: perf_counter / CLOCK_MONOTONIC around run(n) + a small D2H read that
blocks until the device is done; warm-up excluded; median + IQR of repeats.
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fair_common as fc  # noqa: E402

REPEATS = int(os.environ.get("BENCH_REPEATS", "5"))
TARGET_S = float(os.environ.get("TARGET_S", "1.0"))
CASES = os.environ.get("CASES", "macro,8,16,32,64,128").split(",")
R_LIST = [int(x) for x in os.environ.get("R_LIST", "1,16,64,256,1024").split(",")]
K_LIST = [int(x) for x in os.environ.get("K_LIST", "1,2,4,8,16").split(",")]
J_BENCH = 2.6e11          # mid-transition current (P_sw ~ 0.5 at 2 ns, n = 16)


def build(mm, case, R, seed=1):
    if case == "macro":
        return fc.make_macrospin(mm, R, J_BENCH, seed=seed)
    return fc.make_batched(mm, R, int(case), J_BENCH, seed=seed)


def sync(obj):
    if hasattr(obj, "get_mz"):
        obj.get_mz()
    else:
        obj.get_avg_m()


def iqr(x):
    q = np.percentile(x, [25, 75])
    return float(q[1] - q[0])


def time_obj(obj, n):
    ts = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        obj.run(n)
        sync(obj)
        ts.append(time.perf_counter() - t0)
    return ts


def pick_steps(obj, target=TARGET_S, lo=50, hi=200000):
    obj.run(200)
    sync(obj)                      # warm-up (cuFFT plans, caches, clocks)
    t0 = time.perf_counter()
    obj.run(50)
    sync(obj)
    per = (time.perf_counter() - t0) / 50
    return int(min(hi, max(lo, target / per))), per


# --------------------------------------------------------------------------- #
def batched(out):
    mm = fc.import_mm()
    res = {"what": "batched", "module": fc.CSD_PY, "version": mm.__version__,
           "repeats": REPEATS, "gpu_before": fc.gpu_info(), "cases": []}
    for case in CASES:
        rec = {"case": case, "cells": 1 if case == "macro" else int(case) ** 2, "by_R": {}}
        for R in R_LIST:
            try:
                o = build(mm, case, R)
                n, _ = pick_steps(o)
                ts = time_obj(o, n)
                del o
            except Exception as e:      # OOM etc.
                rec["by_R"][str(R)] = {"error": str(e)[:300]}
                print(case, R, "ERROR", e, flush=True)
                continue
            med = statistics.median(ts)
            rec["by_R"][str(R)] = {
                "n_steps": n, "t_all": ts, "t_med": med, "t_iqr": iqr(ts),
                "s_per_step": med / n,
                "thr_rep_step_per_s": R * n / med,
                "thr_iqr": R * n * iqr(ts) / med ** 2}
            print(f"{case:>6} R={R:5d} n={n:6d} {med/n*1e6:9.2f} us/step "
                  f"{R*n/med:.3e} rep*step/s", flush=True)
        # sequential-R baseline = R * t(R=1) (the manuscript's definition)
        if "1" in rec["by_R"] and "thr_rep_step_per_s" in rec["by_R"]["1"]:
            rec["seq_thr_rep_step_per_s"] = rec["by_R"]["1"]["thr_rep_step_per_s"]
        res["cases"].append(rec)
    # explicit check of the extrapolation: 16 truly sequential R=1 runs
    # (fresh object per trial, as a per-trial loop would do) for 16x16
    try:
        n = 2000
        o = build(mm, "16", 1)
        o.run(200); sync(o); del o
        t0 = time.perf_counter()
        for k in range(16):
            o = build(mm, "16", 1, seed=100 + k)
            o.run(n); sync(o); del o
        tt = time.perf_counter() - t0
        res["seq_loop_check_16x16"] = {"trials": 16, "n_steps": n, "wall_s": tt,
                                       "thr_rep_step_per_s": 16 * n / tt}
        print("seq loop 16 trials fresh objects:", 16 * n / tt, flush=True)
    except Exception as e:
        res["seq_loop_check_16x16"] = {"error": str(e)}
    res["gpu_after"] = fc.gpu_info()
    Path(out).write_text(json.dumps(res, indent=1))
    print("wrote", out)


# --------------------------------------------------------------------------- #
def _worker(case, idx, n, chunks, reps, barrier, q):
    try:
        mm = fc.import_mm()
        o = build(mm, case, 1, seed=1000 + idx)
        o.run(200)
        sync(o)
        q.put(("ready", idx, None))
        for r in range(reps):
            barrier.wait(timeout=600)
            stamps = [time.monotonic()]
            for _ in range(chunks):
                o.run(n)
                sync(o)
                stamps.append(time.monotonic())
            q.put(("rep", idx, (r, stamps)))
        barrier.wait(timeout=600)
    except Exception as e:
        q.put(("error", idx, repr(e)))
        try:
            barrier.abort()
        except Exception:
            pass


def window_throughput(stamp_lists, n):
    """Aggregate rate over the window where ALL processes are running:
    count chunks entirely inside [max start, min end]."""
    w0 = max(s[0] for s in stamp_lists)
    w1 = min(s[-1] for s in stamp_lists)
    steps = 0
    for s in stamp_lists:
        for a, b in zip(s[:-1], s[1:]):
            if a >= w0 and b <= w1:
                steps += n
    # chunk-boundary loss is bounded; also report the simple full-span rate
    span = max(s[-1] for s in stamp_lists) - min(s[0] for s in stamp_lists)
    total = n * sum(len(s) - 1 for s in stamp_lists)
    return (steps / (w1 - w0) if w1 > w0 and steps else float("nan")), total / span


def concurrent(out, tag):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    mm = fc.import_mm()
    res = {"what": "concurrent_R1_processes", "mps": tag, "module": fc.CSD_PY,
           "version": mm.__version__, "repeats": REPEATS,
           "env_mps_pipe": os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
           "gpu_before": fc.gpu_info(), "cases": []}
    for case in CASES:
        o = build(mm, case, 1)
        n_tot, per = pick_steps(o, target=TARGET_S)
        del o
        chunks = 20
        n = max(10, n_tot // chunks)
        rec = {"case": case, "s_per_step_R1_alone": per, "chunk_steps": n,
               "chunks": chunks, "by_K": {}}
        for K in K_LIST:
            barrier = ctx.Barrier(K + 1)
            q = ctx.Queue()
            ps = [ctx.Process(target=_worker, args=(case, i, n, chunks, REPEATS, barrier, q))
                  for i in range(K)]
            for p in ps:
                p.start()
            ready, err, reps = 0, None, {}
            try:
                while ready < K and err is None:
                    kind, idx, payload = q.get(timeout=600)
                    if kind == "ready":
                        ready += 1
                    elif kind == "error":
                        err = payload
                for r in range(REPEATS):
                    if err:
                        break
                    barrier.wait(timeout=600)
                    got = []
                    while len(got) < K and err is None:
                        kind, idx, payload = q.get(timeout=1800)
                        if kind == "rep":
                            got.append(payload[1])
                        elif kind == "error":
                            err = payload
                    if not err:
                        reps[r] = got
                if not err:
                    barrier.wait(timeout=600)
            except Exception as e:
                err = err or repr(e)
            for p in ps:
                p.join(timeout=60)
                if p.is_alive():
                    p.terminate()
            if err:
                rec["by_K"][str(K)] = {"error": str(err)[:300]}
                print(case, "K", K, "ERROR", err, flush=True)
                continue
            win, span = zip(*[window_throughput(reps[r], n) for r in sorted(reps)])
            med = statistics.median(win)
            rec["by_K"][str(K)] = {"thr_window_all": list(win), "thr_span_all": list(span),
                                   "thr_rep_step_per_s": med, "thr_iqr": iqr(win)}
            print(f"{case:>6} {tag} K={K:3d} {med:.3e} rep*step/s "
                  f"(span {statistics.median(span):.3e})", flush=True)
        res["cases"].append(rec)
    res["gpu_after"] = fc.gpu_info()
    Path(out).write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    if sys.argv[1] == "batched":
        batched(sys.argv[2])
    elif sys.argv[1] == "concurrent":
        concurrent(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
