"""Matched-integrator throughput supplement (float32, RTX 5060 Ti, one session).

Why: Table 2 times RK4 (Claude-SD, mumax3, MuMax-CO) and Dormand-Prince (mumax+).
MuMax-CO replays CUDA Graphs only for Heun, RK23, RK45DP, RK56 and BackwardEuler
(its engine/graphrun.go, tryRunGraph), not for RK4.  Here all four codes run the
SAME fixed-step Heun scheme (2 field evaluations per step) on the same grid,
material and fields (exchange + demag, no applied field), so that MuMax-CO uses its
whole-step graph; the mumax family is also timed with fixed-step RK45DP and RK4.

Modes (driver, run under the bench_guard lock):
  python run_heun_matched.py dyn   out.json     # T = 0 grids
  python run_heun_matched.py graph out.json     # Claude-SD f32 RK4, graph on / off
  python run_heun_matched.py therm out.json     # Heun, T = 300 K
  python run_heun_matched.py tile  out.json     # replica tiling incl. mumax+ (NB31 layer)
Every configuration: PROCS processes, interleaved between solvers, CHUNKS timed chunks
of about 1 s each after a warm-up chunk; each time stamp follows a blocking read-back.
ms/step = median over all chunks, iqr = interquartile range.
"""
import json, os, pathlib, statistics, subprocess, sys, tempfile, time

H = pathlib.Path(__file__).resolve().parent
ROOT = H.parents[2]
FAIR = ROOT / "benchmarks/batching_fair"
PY_CSD = os.environ.get("PY_CSD", sys.executable)        # python that loads the CSD module
PY_MXP = os.environ.get("PY_MXP", sys.executable).split("|")  # python with mumaxplus
CUDA_BIN = r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64"
MODULE = str(ROOT / "build/windows-msvc-cuda-f32/python")
EXE = {"mumax3": os.environ.get("MUMAX3_EXE", "D:/Mumax3/mumax3.exe"),
       "mumax-co": os.environ.get("MUMAXCO_EXE", "mumax3-co.exe")}
PROCS = int(os.environ.get("PROCS", "3")); CHUNKS = int(os.environ.get("CHUNKS", "3"))
TARGET = float(os.environ.get("TARGET_S", "1.0"))
MS, A, AL, DX = 860e3, 13e-12, 0.02, 4e-9
EV = {"heun": 2, "rk4": 4, "rk4_nograph": 4, "dp": 6}
DT = {"heun": 1e-14, "rk4": 5e-14, "rk4_nograph": 5e-14, "dp": 5e-14}
GRIDS = [(200, 50, 1), (128, 128, 4), (180, 180, 4), (224, 224, 4), (256, 256, 4), (320, 320, 4),
         (300, 300, 6), (500, 500, 10), (256, 256, 1), (512, 512, 1), (1024, 1024, 1)]


# ------------------------------- workers ------------------------------- #
def timed(step_n, sync, target=TARGET):
    step_n(50); sync(); t = time.perf_counter(); step_n(50); sync()
    n = max(20, int(target / ((time.perf_counter() - t) / 50)))
    step_n(n); sync()                                    # warm-up chunk
    out = []
    for _ in range(CHUNKS):
        t = time.perf_counter(); step_n(n); sync(); out.append((time.perf_counter() - t) / n * 1e3)
    print("RES " + json.dumps({"n": n, "ms": out}))


def import_csd():
    os.add_dll_directory(CUDA_BIN); sys.path.insert(0, MODULE)
    import micromag as mm
    return mm


def w_csd(kind, nx, ny, nz, T):
    mm = import_csd()
    g = mm.StructuredGrid(nx, ny, nz, DX, DX, DX)
    mat = mm.Material(); mat.Ms, mat.A_exchange, mat.alpha, mat.K_uniaxial = MS, A, AL, 0.0
    dem, ex = mm.DemagFieldGPU(g), mm.ExchangeFieldGPU(g)
    fs = mm.FieldSumGPU(); fs.add(ex)
    m = mm.VectorField3D(g); m.set_uniform(mm.Vec3(1, 0.1, 0)); m.normalize(); out = mm.VectorField3D(g)
    none = mm.SpinTorqueSumGPU()      # empty: this overload runs the same kernels without a graph
    if kind == "heun":
        I = mm.HeunIntegratorGPU(g, DT[kind], 1); f = lambda: I.step(mat, dem, fs, T)
    else:
        I = mm.RK4IntegratorGPU(g, DT[kind])
        f = (lambda: I.step(mat, dem, fs)) if kind == "rk4" else (lambda: I.step(mat, dem, fs, none))
    I.upload(m)

    def go(n):
        for _ in range(n): f()
    timed(go, lambda: I.download(out))
    assert abs(sum(mm.to_numpy(out)[0, 0, 0] ** 2) - 1) < 1e-3


def w_mxp(kind, nx, ny, nz, T):
    from mumaxplus import World, Grid, Ferromagnet
    w = World(cellsize=(DX, DX, DX)); m = Ferromagnet(w, Grid((nx, ny, nz)))
    m.msat, m.aex, m.alpha = MS, A, AL; m.magnetization = (1, 0.1, 0)
    if T: m.temperature = T
    ts = w.timesolver; ts.set_method({"heun": "Heun", "dp": "DormandPrince"}[kind])
    ts.adaptive_timestep = False; ts.timestep = DT[kind]
    timed(ts.steps, lambda: m.magnetization.average())


def w_csd_tile(n, R):
    sys.path.insert(0, str(FAIR)); os.environ["CSD_PY"] = MODULE
    os.add_dll_directory(CUDA_BIN); import fair_common as fc
    mm = fc.import_mm(); b = fc.make_batched(mm, R, n, 2.6e11)
    timed(b.run, b.get_avg_m)


def w_mxp_tile(n, R, gap):
    import numpy as np
    sys.path.insert(0, str(FAIR)); import fair_common as fc
    from mumaxplus import World, Grid, Ferromagnet
    t = int(round(R ** .5)); N = t * (n + gap); on = ((np.arange(N) - gap // 2) % (n + gap)) < n
    geo = (on[None, :, None] & on[None, None, :]); assert geo.sum() == R * n * n
    w = World(cellsize=(fc.DX, fc.DY, fc.DZ)); m = Ferromagnet(w, Grid((N, N, 1)), geometry=geo)
    m.msat, m.aex, m.alpha, m.ku1, m.anisU = fc.MS, fc.A_EX, fc.ALPHA, fc.KU, (0, 0, 1)
    m.pol, m.Lambda, m.epsilon_prime, m.fixed_layer = fc.P_POL, 1, 0, (0, 0, 1)
    m.free_layer_thickness = fc.D_FREE; m.jcur = (0, 0, -2.6e11); m.temperature = fc.T_K
    m.magnetization = (0, 0, 1)
    ts = w.timesolver; ts.set_method("Heun"); ts.adaptive_timestep = False; ts.timestep = fc.DT
    timed(ts.steps, lambda: m.magnetization.average())


# ------------------------------- mumax3 family ------------------------------- #
def mx3(exe, head, per_guess_steps=None):
    """Two runs of the script: a probe for the step time, then the timed one."""
    def run(n, chunks):
        # Steps(10) < graphMinSteps runs un-graphed and fills the buffer pool first:
        # MuMax-CO's Heun graph crashes when the pool is first grown during capture.
        body = head + f'Steps(10)\nSteps({n})\nprint("AV", m.comp(0).average())\nprint("TC", Now().UnixNano())\n'
        body += (f'for c := 0; c < {chunks}; c++ {{\n Steps({n})\n print("AV", m.comp(0).average())\n'
                 ' print("TC", Now().UnixNano())\n}\n')
        d = pathlib.Path(tempfile.mkdtemp(prefix="hm_")); (d / "r.mx3").write_text(body)
        p = subprocess.run([exe, "-http", "", "-cache", str(pathlib.Path(tempfile.gettempdir()) / "hm_cache"),
                            "-o", str(d / "o"), str(d / "r.mx3")], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=1800)
        txt = p.stdout + p.stderr
        st = [int(l.split()[1]) * 1e-6 for l in txt.splitlines() if l.startswith("//TC ")]
        if p.returncode or len(st) != chunks + 1: raise RuntimeError(txt[-800:])
        return [(b - a) / n for a, b in zip(st, st[1:])]
    ms = run(60, 2)[-1]; n = max(40, int(TARGET * 1e3 / ms))
    return {"n": n, "ms": run(n, CHUNKS)}


def head_dyn(kind, nx, ny, nz, T):
    s = {"heun": 2, "rk4": 4, "dp": 5}[kind]
    return (f"SetGridSize({nx},{ny},{nz})\nSetCellSize({DX},{DX},{DX})\nMsat={MS}\nAex={A}\nalpha={AL}\n"
            f"SetSolver({s})\nFixDt={DT[kind]}\nm=uniform(1,0.1,0)\n" + (f"Temp={T}\nThermSeed(1)\n" if T else ""))


def head_tile(n, R, gap):
    sys.path.insert(0, str(FAIR)); os.environ["TILE_GEOM"] = "repeat"; import fair_common as fc
    s = fc.mx3_script(n, 2.6e11, 1, 1, 1, tiles=int(round(R ** .5)), gap=gap, timed=False)
    return s[:s.index("Steps(1)")]


# ------------------------------- driver ------------------------------- #
def child(py, *a):
    p = subprocess.run([*py, str(H / "run_heun_matched.py"), *map(str, a)], capture_output=True, text=True, timeout=1800)
    for l in p.stdout.splitlines():
        if l.startswith("RES "): return json.loads(l[4:])
    raise RuntimeError((p.stdout + p.stderr)[-800:])


def idle():
    r = subprocess.run([sys.executable, "D:/dev-cache/scripts/bench_guard.py", "check", "--host", "local"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (r.stdout + r.stderr).strip().splitlines()[:12]


def campaign(jobs, out):
    """jobs: list of (label dict, callable); one round over a grid's solvers per process repeat."""
    res = {"started": time.strftime("%F %T"), "procs": PROCS, "chunks": CHUNKS, "idle_start": idle(),
           "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,temperature.gpu",
                                  "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(), "records": []}
    for group in jobs:
        recs = [dict(lab, ms=[], n=[]) for lab, _ in group]
        for _ in range(PROCS):
            for r, (_, f) in zip(recs, group):
                try: x = f(); r["ms"] += x["ms"]; r["n"].append(x["n"])
                except Exception as e: r["error"] = str(e)[-400:]
        for r in recs:
            if r["ms"]:
                q = statistics.quantiles(r["ms"], n=4) if len(r["ms"]) > 2 else [0, 0, 0]
                r["ms_step"], r["iqr"] = statistics.median(r["ms"]), q[2] - q[0]
            print({k: v for k, v in r.items() if k not in ("ms", "n")}, flush=True)
        res["records"] += recs; res["idle_end"] = idle(); res["ended"] = time.strftime("%F %T")
        pathlib.Path(out).write_text(json.dumps(res, indent=1))


def dyn_group(g, kinds, T=0):
    out = []
    for solver, kind in kinds:
        lab = {"solver": solver, "integrator": kind, "grid": g, "cells": g[0] * g[1] * g[2], "T": T, "evals": EV[kind]}
        f = ((lambda k=kind: child([PY_CSD], "w_csd", k, *g, T)) if solver == "claude-sd" else
             (lambda k=kind: child(PY_MXP, "w_mxp", k, *g, T)) if solver == "mumax+" else
             (lambda k=kind, e=EXE.get(solver): mx3(e, head_dyn(k, *g, T))))
        out.append((lab, f))
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] in ("w_csd", "w_mxp"):
        globals()[a[0]](a[1], int(a[2]), int(a[3]), int(a[4]), float(a[5]))
    elif a[0] == "w_csd_tile": w_csd_tile(int(a[1]), int(a[2]))
    elif a[0] == "w_mxp_tile": w_mxp_tile(int(a[1]), int(a[2]), int(a[3]))
    elif a[0] == "dyn":
        K = [("claude-sd", "heun"), ("mumax3", "heun"), ("mumax-co", "heun"), ("mumax+", "heun"), ("claude-sd", "rk4"),
             ("mumax3", "rk4"), ("mumax-co", "rk4"), ("mumax3", "dp"), ("mumax-co", "dp"), ("mumax+", "dp")]
        campaign([dyn_group(g, K) for g in (GRIDS[:int(os.environ.get("NG", "99"))])], a[1])
    elif a[0] == "graph":
        campaign([dyn_group(g, [("claude-sd", "rk4"), ("claude-sd", "rk4_nograph")])
                  for g in (GRIDS[0], GRIDS[1], GRIDS[8], GRIDS[2], GRIDS[6])], a[1])
    elif a[0] == "therm":
        campaign([dyn_group(g, [("claude-sd", "heun"), ("mumax3", "heun"), ("mumax+", "heun")], 300.0)
                  for g in (GRIDS[0], GRIDS[3])], a[1])
    elif a[0] == "tile":
        jobs = []
        for n in (8, 16):
            for R in map(int, os.environ.get("TILE_R", "256,1024").split(",")):
                grp = [({"solver": "claude-sd", "side": n, "R": R}, lambda n=n, R=R: child([PY_CSD], "w_csd_tile", n, R))]
                for gap in (n // 4, n // 2, n):
                    grp += [({"solver": "mumax3", "side": n, "R": R, "gap": gap},
                             lambda n=n, R=R, gap=gap: mx3(EXE["mumax3"], head_tile(n, R, gap))),
                            ({"solver": "mumax+", "side": n, "R": R, "gap": gap},
                             lambda n=n, R=R, gap=gap: child(PY_MXP, "w_mxp_tile", n, R, gap))]
                jobs.append(grp)
        campaign(jobs, a[1])
