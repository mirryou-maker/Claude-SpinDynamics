"""(2026-12-02 RNG-fix recompute: copy of benchmarks/wer_splitting/run_wer_splitting.py;
same stages, grids, seeds, G, Rg, dt; adds provenance to <stage>_meta.json and
skips a stage whose CSV already exists. Needs env MICROMAG_BUILD, CSD_SRC.)
F1: batched rare-event WER estimation (macrospin) -- validation campaign.

Stages (python run_wer_splitting.py <stage> ...):
  mc    unbiasedness: weighted ensemble (WE) and Roy-2016 splitting vs direct
        batched MC (2^20 trials per current) where 1e-3 <= WER <= 1e-1
  fp    WE and Roy splitting vs the Fokker-Planck reference down to ~1e-10
  dt    WE at dt = 5e-14 (half step) vs dt = 1e-13 at i = 2
  kill0 Roy splitting with mz_kill = 0 (threshold mismatch demo)
  calibdt as calib, WE at i = 1.5 with dt = 5e-14
  calib 8 independent runs per (method, i): CI calibration + pooled FP test
  fpref FP reference table (N = 16000/32000, Richardson) for all (i, t)

Every run writes CSV rows to results/<stage>.csv (one row per method, i, t)
with: mean over G i.i.d. groups, standard error, 95 % Student-t CI, G, slots
per group, replica-steps per group up to t, slot occupancy, max weight-sum
deviation. Figures are made from these CSVs only (make_figures.py).
Wall-clock numbers in these CSVs are functional (local, shared GPU) and are
NOT used as performance claims; cost is reported in replica-steps.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from common import (DELTA, JC0, TAU_N, X_THR, PROV, engine, fp_reference, mm,
                    rare_event)

RES = Path(__file__).resolve().parent / "results"
RES.mkdir(exist_ok=True)

DT = 1e-13
TAU = 25e-12
# output grids (multiples of 25 ps)
GRID_MC = {1.5: [1.0, 1.25, 1.5, 1.75], 2.0: [0.6, 0.7, 0.8, 0.9, 1.0],
           3.0: [0.35, 0.4, 0.45, 0.5]}
GRID_FP = {1.5: list(np.round(np.arange(1.0, 4.26, 0.25), 3)),
           2.0: list(np.round(np.arange(0.5, 2.26, 0.125), 3)),
           3.0: list(np.round(np.arange(0.25, 1.26, 0.125), 3))}
ROY_SPLIT = {1.5: 0.95, 2.0: 0.95, 3.0: 0.97}   # Roy 2016 Fig. 3 trend (higher for larger I)

FIELDS = ["stage", "method", "i", "t_ns", "mean", "sem", "ci_lo", "ci_hi", "G", "Rg",
          "replica_steps_per_group", "occupancy_mean", "occupancy_min",
          "weight_sum_maxdev", "dt", "tau", "seed", "wall_s"]


RAW = {}   # per-group estimates and occupancy traces -> results/<stage>_groups.npz


def rows_from(res, stage, i, seed, wall, dt=DT):
    tag = f"{res.method}_i{i}_dt{dt:.0e}_s{seed}"     # seed: one key per run
    RAW[tag + "_t"] = res.t
    RAW[tag + "_wer"] = res.wer
    RAW[tag + "_occ"] = res.occupancy
    lo, hi = res.ci()
    m, s = res.mean(), res.sem()
    out = []
    occ = res.occupancy
    for k, t in enumerate(res.t):
        nint = int(round(t / (res.info.get("tau", t))))  # intervals up to t
        if res.method == "direct":
            steps = res.slots_per_group * int(round(t / dt))
            occ_m = occ_n = 1.0
        else:
            n_tau = int(round(res.info["tau"] / dt))
            steps = int(np.sum(occ[:nint]) * res.slots_per_group * res.G * n_tau / res.G)
            occ_m = float(np.mean(occ[:nint])); occ_n = float(np.min(occ[:nint]))
        wdev = float(np.max(np.abs(res.weight_sum - 1.0))) if res.weight_sum.size else 0.0
        out.append(dict(stage=stage, method=res.method, i=i, t_ns=round(t * 1e9, 4),
                        mean=m[k], sem=s[k], ci_lo=lo[k], ci_hi=hi[k], G=res.G,
                        Rg=res.slots_per_group, replica_steps_per_group=steps,
                        occupancy_mean=occ_m, occupancy_min=occ_n, weight_sum_maxdev=wdev,
                        dt=dt, tau=res.info.get("tau", ""), seed=seed, wall_s=round(wall, 2)))
    return out


def write(stage, rows, extra=None):
    p = RES / f"{stage}.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    dts = sorted({float(r["dt"]) for r in rows})
    meta = dict(stage=stage, micromag=getattr(mm, "__version__", "?"),
                numpy=np.__version__,
                Jc0=JC0, Delta=DELTA, tau_N=TAU_N, x_thr=X_THR,
                dt=dts[0] if len(dts) == 1 else dts, tau=TAU,
                date=time.strftime("%Y-%m-%d %H:%M"), provenance=PROV)
    if extra:
        meta.update(extra)
    (RES / f"{stage}_meta.json").write_text(json.dumps(meta, indent=1))
    np.savez_compressed(RES / f"{stage}_groups.npz", **RAW)
    RAW.clear()
    print(f"wrote {p}")


def run_we(i, ts, G, Rg, seed, dt=DT):
    e = engine(G * Rg, i, seed=seed, dt=dt)
    t0 = time.time()
    r = rare_event.weighted_ensemble(e, G, np.array(ts) * 1e-9, dt, TAU, x_thr=X_THR,
                                     seed=seed)
    return r, time.time() - t0


def run_roy(i, ts, G, Rg, seed, dt=DT):
    e = engine(G * Rg, i, seed=seed, dt=dt)
    t0 = time.time()
    r = rare_event.fixed_threshold_splitting(e, G, np.array(ts) * 1e-9, dt, TAU,
                                             mz_split=ROY_SPLIT[i], mz_kill=X_THR,
                                             x_thr=X_THR, seed=seed)
    return r, time.time() - t0


def run_direct(i, ts, G, Rg, seed, dt=DT):
    e = engine(G * Rg, i, seed=seed, dt=dt)
    t0 = time.time()
    r = rare_event.direct(e, G, np.array(ts) * 1e-9, dt, tau=50e-12, x_thr=X_THR)
    return r, time.time() - t0


def stage_mc():
    rows = []
    for i, ts in GRID_MC.items():
        r, w = run_direct(i, ts, 64, 16384, seed=100 + int(10 * i))
        rows += rows_from(r, "mc", i, 100 + int(10 * i), w)
        print(f"i={i} direct {w:.1f}s  {r.mean()}")
        r, w = run_we(i, ts, 256, 256, seed=200 + int(10 * i))
        rows += rows_from(r, "mc", i, 200 + int(10 * i), w)
        print(f"i={i} WE {w:.1f}s  {r.mean()}")
        r, w = run_roy(i, ts, 256, 256, seed=300 + int(10 * i))
        rows += rows_from(r, "mc", i, 300 + int(10 * i), w)
        print(f"i={i} Roy {w:.1f}s  {r.mean()}")
    write("mc", rows)


def stage_fp():
    rows = []
    for i, ts in GRID_FP.items():
        r, w = run_we(i, ts, 256, 256, seed=400 + int(10 * i))
        rows += rows_from(r, "fp", i, 400 + int(10 * i), w)
        print(f"i={i} WE {w:.1f}s")
        r, w = run_roy(i, ts, 256, 256, seed=500 + int(10 * i))
        rows += rows_from(r, "fp", i, 500 + int(10 * i), w)
        print(f"i={i} Roy {w:.1f}s  occ_min={r.occupancy.min():.3f}")
    write("fp", rows)


def stage_dt():
    rows = []
    i, ts = 2.0, GRID_FP[2.0]
    for dt, seed in ((1e-13, 610), (5e-14, 611)):
        r, w = run_we(i, ts, 256, 256, seed=seed, dt=dt)
        rows += rows_from(r, "dt", i, seed, w, dt=dt)
        print(f"dt={dt} WE {w:.1f}s")
    write("dt", rows)


def stage_calib():
    """CI calibration: 8 independent runs (G=256 each, different seeds) per
    (method, i). The spread of the run means is compared with the per-run
    Student-t sem, and the pooled estimate (G=2048) with FP."""
    rows = []
    for i in (1.5, 2.0, 3.0):
        for k in range(8):
            seed = 1000 + 100 * int(10 * i) + k
            r, w = run_we(i, GRID_FP[i], 256, 256, seed=seed)
            rows += rows_from(r, "calib", i, seed, w)
            if i == 2.0:
                r, w = run_roy(i, GRID_FP[i], 256, 256, seed=seed + 50)
                rows += rows_from(r, "calib", i, seed + 50, w)
            print(f"calib i={i} k={k} {w:.1f}s", flush=True)
    write("calib", rows)


def stage_calibdt():
    """Same as calib for WE at i = 1.5 but dt = 5e-14 (time-step bias check of
    the 3-5 % excess over FP seen at 1e-8..1e-10 with dt = 1e-13)."""
    rows = []
    i = 1.5
    for k in range(8):
        seed = 3000 + k
        r, w = run_we(i, GRID_FP[i], 256, 256, seed=seed, dt=5e-14)
        rows += rows_from(r, "calibdt", i, seed, w, dt=5e-14)
        print(f"calibdt k={k} {w:.1f}s", flush=True)
    write("calibdt", rows)


def stage_kill0():
    """Roy's original discontinuation level mz_kill = 0 with the WER threshold
    x_thr = -0.5 (threshold mismatch): compare with direct MC in results/mc.csv."""
    rows = []
    for i, ts in GRID_MC.items():
        e = engine(256 * 256, i, seed=700 + int(10 * i))
        t0 = time.time()
        r = rare_event.fixed_threshold_splitting(e, 256, np.array(ts) * 1e-9, DT, TAU,
                                                 mz_split=ROY_SPLIT[i], mz_kill=0.0,
                                                 x_thr=X_THR, seed=700 + int(10 * i))
        rows += rows_from(r, "kill0", i, 700 + int(10 * i), time.time() - t0)
        print(f"kill0 i={i} {r.mean()}", flush=True)
    write("kill0", rows)


def stage_fpref():
    rows = []
    grids = {i: sorted(set(GRID_MC[i]) | set(GRID_FP[i])) for i in GRID_FP}
    with open(RES / "fpref.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "t_ns", "wer_fp_extrap", "fp_err", "wer_fp_N32000"])
        for i, ts in grids.items():
            ext, err, fine = fp_reference(i, np.array(ts) * 1e-9)
            for t, a, b, c in zip(ts, ext, err, fine):
                w.writerow([i, t, a, b, c])
            print(f"FP i={i} done")
    print("wrote fpref.csv")


if __name__ == "__main__":
    for st in sys.argv[1:]:
        if (RES / f"{st}.csv").exists():
            print("exists", st); continue
        {"mc": stage_mc, "fp": stage_fp, "dt": stage_dt, "fpref": stage_fpref,
         "calib": stage_calib, "calibdt": stage_calibdt,
         "kill0": stage_kill0}[st]()
