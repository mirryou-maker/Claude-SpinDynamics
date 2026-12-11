"""mumax3 timing alternatives (run under the bench_guard lock; see run_timing.sh).

  python bench_mx3.py single     <out.json>          # isolated magnet, 1 process
  python bench_mx3.py concurrent <out.json> <tag>    # K concurrent single-magnet processes
  python bench_mx3.py tiled      <out.json>          # R magnets tiled in one grid, gap g

Same physics as Claude-SD (fair_common): Heun (SetSolver(2)), FixDt = 1e-13,
Temp = 300 K, Slonczewski STT at J = 2.6e11 A/m^2, demag on (open BC).
mumax3 computes in float32 only.

Timing is taken INSIDE mumax3 (steady state, after warm-up steps): the script
prints a CLOCK_REALTIME ns stamp after each chunk of steps, so process start-up,
kernel-cache load and FFT-plan set-up are excluded (favours mumax3).
Concurrent runs: aggregate throughput over the window in which all K processes
are in their timed phase (same estimator as bench_csd.py).
"""
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fair_common as fc  # noqa: E402
from bench_csd import window_throughput, iqr  # noqa: E402

REPEATS = int(os.environ.get("BENCH_REPEATS", "5"))
TARGET_S = float(os.environ.get("TARGET_S", "2.0"))
J_BENCH = 2.6e11
TMP = Path(os.environ.get("MX3_TMP", "/tmp"))
CACHE = "/tmp/mx3cache_fair"
WARM = 300


def chunked_script(n, seed, n_chunk, chunks, tiles=1, gap=0):
    s = fc.mx3_script(n, J_BENCH, seed, WARM, 1, tiles=tiles, gap=gap, timed=False)
    # replace the trailing "Steps(1)" + MZ print with chunked, time-stamped steps
    body = s.rsplit("Steps(1)", 1)[0]
    body += 'print("TC", Now().UnixNano())\n'
    body += f"for c := 0; c < {chunks}; c++ {{\n  Steps({n_chunk})\n  print(\"TC\", Now().UnixNano())\n}}\n"
    return body


def run_script(text, wd):
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "run.mx3").write_text(text)
    r = subprocess.run([fc.MUMAX3, "-cache", CACHE, "-http", "", "run.mx3"],
                       capture_output=True, text=True, cwd=wd)
    stamps = [int(l.split()[1]) * 1e-9 for l in (r.stdout + r.stderr).splitlines()
              if l.startswith("//TC ")]
    if len(stamps) < 2:
        raise RuntimeError((r.stdout + r.stderr)[-1500:])
    return stamps


def probe(n, tiles=1, gap=0):
    """Seconds per step (steady) from a short run."""
    st = run_script(chunked_script(n, 1, 100, 2, tiles, gap),
                    Path(tempfile.mkdtemp(prefix="probe_", dir=TMP)))
    return (st[-1] - st[1]) / 100


# --------------------------------------------------------------------------- #
def single(out):
    res = {"what": "mumax3_single", "repeats": REPEATS, "gpu_before": fc.gpu_info(),
           "cases": []}
    for n in [int(x) for x in os.environ.get("NS", "8,16,32,64,128").split(",")]:
        per = probe(n)
        chunks = 10
        nc = max(20, int(TARGET_S / per / chunks))
        thr = []
        for r in range(REPEATS):
            st = run_script(chunked_script(n, 10 + r, nc, chunks),
                            Path(tempfile.mkdtemp(prefix=f"s{n}_", dir=TMP)))
            thr.append(nc * chunks / (st[-1] - st[0]))
        med = statistics.median(thr)
        res["cases"].append({"case": str(n), "cells": n * n, "chunk_steps": nc,
                             "chunks": chunks, "thr_all": thr,
                             "thr_rep_step_per_s": med, "thr_iqr": iqr(thr)})
        print(f"mx3 single n={n:4d} {1e6/med:9.2f} us/step {med:.3e} rep*step/s", flush=True)
    res["gpu_after"] = fc.gpu_info()
    Path(out).write_text(json.dumps(res, indent=1))
    print("wrote", out)


def concurrent(out, tag):
    K_LIST = [int(x) for x in os.environ.get("K_LIST", "1,2,4,8,16").split(",")]
    res = {"what": "mumax3_concurrent", "mps": tag, "repeats": REPEATS,
           "env_mps_pipe": os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
           "gpu_before": fc.gpu_info(), "cases": []}
    for n in [int(x) for x in os.environ.get("NS", "16,64").split(",")]:
        per = probe(n)
        chunks = 20
        nc = max(20, int(TARGET_S / per / chunks))
        rec = {"case": str(n), "s_per_step_alone": per, "chunk_steps": nc,
               "chunks": chunks, "by_K": {}}
        for K in K_LIST:
            # chunks per process scaled with K so that the common window
            # dominates the start-up skew (each process slows ~K-fold when
            # the GPU is saturated, so keep chunks fixed but long)
            win, span, err = [], [], None
            for r in range(REPEATS):
                base = Path(tempfile.mkdtemp(prefix=f"c{n}_K{K}_", dir=TMP))
                try:
                    with ThreadPoolExecutor(K) as ex:
                        sts = list(ex.map(lambda i: run_script(
                            chunked_script(n, 100 * r + i, nc, chunks), base / f"p{i}"),
                            range(K)))
                except Exception as e:
                    err = repr(e)
                    break
                w, s = window_throughput(sts, nc)
                win.append(w)
                span.append(s)
            if err:
                rec["by_K"][str(K)] = {"error": err[:300]}
                print("mx3", n, K, "ERROR", err[:200], flush=True)
                continue
            med = statistics.median(win)
            rec["by_K"][str(K)] = {"thr_window_all": win, "thr_span_all": span,
                                   "thr_rep_step_per_s": med, "thr_iqr": iqr(win)}
            print(f"mx3 conc {tag} n={n} K={K:3d} {med:.3e} rep*step/s "
                  f"(span {statistics.median(span):.3e})", flush=True)
        res["cases"].append(rec)
    res["gpu_after"] = fc.gpu_info()
    Path(out).write_text(json.dumps(res, indent=1))
    print("wrote", out)


def tiled(out):
    MAXC = int(os.environ.get("MAX_CELLS", str(4096 * 4096)))
    reps = int(os.environ.get("TILE_REPEATS", "3"))
    res = {"what": "mumax3_tiled", "repeats": reps, "gpu_before": fc.gpu_info(),
           "cases": []}
    for n in [int(x) for x in os.environ.get("NS", "8,16,32,64").split(",")]:
        # GAPS: gap / magnet size (default 1,3); TILE_R: replicas per grid
        for gm in [float(x) for x in os.environ.get("GAPS", "1,3").split(",")]:
            gap = int(round(gm * n))
            if gap < 1 or (gap + n) % 2:
                continue
            for R in [int(x) for x in os.environ.get("TILE_R", "16,64,256,1024").split(",")]:
                tiles = int(round(R ** 0.5))
                side = tiles * (n + gap)
                rec = {"case": str(n), "gap_cells": gap, "gap_over_size": gm, "R": R,
                       "grid_side": side, "grid_cells": side * side}
                if side * side > MAXC:
                    rec["skipped"] = f"grid {side}^2 > MAX_CELLS"
                    res["cases"].append(rec)
                    continue
                try:
                    per = probe(n, tiles, gap)
                    chunks = 5
                    nc = max(10, int(TARGET_S / per / chunks))
                    thr = []
                    for r in range(reps):
                        st = run_script(chunked_script(n, 7 + r, nc, chunks, tiles, gap),
                                        Path(tempfile.mkdtemp(prefix=f"t{n}_", dir=TMP)))
                        thr.append(R * nc * chunks / (st[-1] - st[0]))
                    med = statistics.median(thr)
                    rec.update(chunk_steps=nc, chunks=chunks, thr_all=thr,
                               thr_rep_step_per_s=med, thr_iqr=iqr(thr),
                               s_per_step=R / med)
                    print(f"mx3 tiled n={n} g={gm:g}x R={R:5d} grid={side}^2 "
                          f"{med:.3e} rep*step/s", flush=True)
                except Exception as e:
                    rec["error"] = repr(e)[:300]
                    print("mx3 tiled", n, gm, R, "ERROR", repr(e)[:200], flush=True)
                res["cases"].append(rec)
    res["gpu_after"] = fc.gpu_info()
    Path(out).write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    {"single": lambda: single(sys.argv[2]),
     "concurrent": lambda: concurrent(sys.argv[2], sys.argv[3]),
     "tiled": lambda: tiled(sys.argv[2])}[sys.argv[1]]()
