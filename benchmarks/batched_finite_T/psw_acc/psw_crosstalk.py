"""(Copy of benchmarks/batching_fair/psw_crosstalk.py;
same J, N, steps, seeds; only the Claude-SD subcommands are re-run. Records go to
../out/psw_acc/psw_<name><PSW_TAG>.json with a provenance block; env CSD_PY = build
python dir, CSD_SRC = source root.)
Correctness + crosstalk P_sw runs (functional, NOT timed; no lock needed).

P_sw = P[<mz>(2 ns) < -0.5] for the NB31 16x16 free layer at 300 K.

Subcommands (each writes results/psw_<name>.json):
  csd_batched            Claude-SD BatchedLLGGPU, all J x N trials in ONE batch
  csd_singles  K         Claude-SD R=1 objects, N trials per J spread over K processes
  mx3_tiled    GAP R     mumax3: R = tiles^2 copies in one grid, gap in cells
  mx3_singles  K N       mumax3 isolated single-magnet runs, K concurrent processes
Usage: python psw_crosstalk.py <sub> [args]
"""
import json
import os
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

N_CELL = 16
J_LIST = [float(x) for x in os.environ.get("PSW_J", "2.5e11,2.6e11,2.7e11").split(",")]
N_TRIAL = int(os.environ.get("PSW_N", "256"))
STEPS = 20000          # 2 ns at dt = 1e-13 s
OUT = HERE.parent / "out" / "psw_acc"
TAG = os.environ.get("PSW_TAG", "")
sys.path.insert(0, str(HERE.parent))
import prov as P_  # noqa: E402
OUT.mkdir(parents=True, exist_ok=True)


def save(name, rec):
    rec["J_list"] = J_LIST
    rec["steps"] = STEPS
    rec["n_cell"] = N_CELL
    rec["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rec["dt"] = fc.DT
    rec["provenance"] = P_.prov(fc.import_mm(), os.environ["CSD_SRC"], fc.CSD_PY)
    p = OUT / f"psw_{name}{TAG}.json"
    p.write_text(json.dumps(rec, indent=1))
    print("wrote", p)


def summarize(mz_by_J):
    out = {}
    for J, mz in mz_by_J.items():
        mz = np.asarray(mz)
        p = float((mz < -0.5).mean())
        out[str(J)] = {"n": int(mz.size), "P_sw": p,
                       "se": float(np.sqrt(max(p * (1 - p), 1e-12) / mz.size)),
                       "mz_mean": float(mz.mean()), "mz": [round(float(x), 5) for x in mz]}
        print(f"  J={J:.3e}  N={mz.size}  P_sw={p:.3f} +- {out[str(J)]['se']:.3f}", flush=True)
    return out


# --------------------------------------------------------------------------- #
def csd_batched():
    if (OUT / f"psw_csd_batched{TAG}.json").exists():
        print("exists"); return
    mm = fc.import_mm()
    Js = np.repeat(J_LIST, N_TRIAL)
    t = time.time()
    b = fc.make_batched(mm, len(Js), N_CELL, Js, seed=20261201)
    b.run(STEPS)
    a = np.array(b.get_avg_m()).reshape(len(J_LIST), N_TRIAL, 3)
    res = {"method": "Claude-SD BatchedLLGGPU, one batch R=%d" % len(Js), "seed": 20261201,
           "wall_s": time.time() - t,
           "by_J": summarize({J: a[i, :, 2] for i, J in enumerate(J_LIST)})}
    save("csd_batched", res)


def _csd_single_worker(args):
    """Run a list of (J, seed) single-replica trials in this process."""
    jobs, = args
    mm = fc.import_mm()
    out = []
    for J, seed in jobs:
        b = fc.make_batched(mm, 1, N_CELL, J, seed=seed)
        b.run(STEPS)
        out.append((J, float(b.get_avg_m()[2])))
        del b
    return out


def csd_singles(K):
    if (OUT / f"psw_csd_singles{TAG}.json").exists():
        print("exists"); return
    import multiprocessing as mp
    jobs = [(J, 900000 + 1000 * i + k) for i, J in enumerate(J_LIST) for k in range(N_TRIAL)]
    chunks = [jobs[w::K] for w in range(K)]
    t = time.time()
    with mp.get_context("spawn").Pool(K) as pool:
        parts = pool.map(_csd_single_worker, [(c,) for c in chunks])
    mz = {J: [] for J in J_LIST}
    for part in parts:
        for J, v in part:
            mz[J].append(v)
    res = {"method": f"Claude-SD R=1 single runs, {K} concurrent processes, distinct seeds",
           "seeds": "900000 + 1000*j_index + k, k = 0..N-1",
           "wall_s": time.time() - t, "by_J": summarize(mz)}
    save("csd_singles", res)


# --------------------------------------------------------------------------- #
def _run_mx3(script_text, workdir, gpu_cache="/tmp/mx3cache_fair"):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    f = workdir / "run.mx3"
    f.write_text(script_text)
    r = subprocess.run([fc.MUMAX3, "-cache", gpu_cache, "-http", "", str(f)],
                       capture_output=True, text=True, cwd=workdir)
    txt = r.stdout + r.stderr
    mz = steady = None
    for line in txt.splitlines():
        if line.startswith("//MZ"):
            mz = float(line.split()[1])
        if line.startswith("//STEADY_S"):
            steady = float(line.split()[1])
    if mz is None:
        raise RuntimeError(txt[-2000:])
    return mz, steady, workdir / "run.out"


def mx3_tiled(gap, R):
    tiles = int(round(np.sqrt(R)))
    assert tiles * tiles == R
    mz = {}
    walls = {}
    base = Path(tempfile.mkdtemp(prefix=f"mx3tile_g{gap}_", dir=os.environ.get("MX3_TMP", "/tmp")))
    for i, J in enumerate(J_LIST):
        reps = []
        nrun = max(1, N_TRIAL // R)
        t = time.time()
        for k in range(nrun):
            s = fc.mx3_script(N_CELL, J, 4242 + 100 * i + k, 0, STEPS, tiles=tiles, gap=gap,
                              save_final=True, timed=False)
            _, _, od = _run_mx3(s, base / f"J{i}_{k}")
            ovf = sorted(od.glob("mfinal*.ovf"))[0]
            _, _, _, d = fc.read_ovf2_binary4(ovf)
            reps.extend(fc.tile_mz(d, N_CELL, gap, tiles).tolist())
        mz[J] = reps
        walls[str(J)] = time.time() - t
    res = {"method": f"mumax3 tiled grid: {R} magnets, gap = {gap} cells "
                     f"({gap / N_CELL:.2f} x magnet size), Heun fixed dt",
           "gap_cells": gap, "R": R, "wall_s_by_J": walls, "by_J": summarize(mz)}
    save(f"mx3_tiled_g{gap}_R{R}", res)


def mx3_singles(K, N):
    base = Path(tempfile.mkdtemp(prefix="mx3single_", dir=os.environ.get("MX3_TMP", "/tmp")))
    jobs = [(i, J, k) for i, J in enumerate(J_LIST) for k in range(N)]

    def one(job):
        i, J, k = job
        s = fc.mx3_script(N_CELL, J, 777000 + 1000 * i + k, 0, STEPS, timed=False)
        mz, _, od = _run_mx3(s, base / f"J{i}_{k}")
        return J, mz

    t = time.time()
    with ThreadPoolExecutor(K) as ex:
        out = list(ex.map(one, jobs))
    mz = {J: [] for J in J_LIST}
    for J, v in out:
        mz[J].append(v)
    res = {"method": f"mumax3 isolated single-magnet runs, {K} concurrent processes",
           "wall_s": time.time() - t, "by_J": summarize(mz)}
    save(f"mx3_singles_N{N}", res)


if __name__ == "__main__":
    sub = sys.argv[1]
    if sub == "csd_batched":
        csd_batched()
    elif sub == "csd_singles":
        csd_singles(int(sys.argv[2]))
    elif sub == "mx3_tiled":
        mx3_tiled(int(sys.argv[2]), int(sys.argv[3]))
    elif sub == "mx3_singles":
        mx3_singles(int(sys.argv[2]), int(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
