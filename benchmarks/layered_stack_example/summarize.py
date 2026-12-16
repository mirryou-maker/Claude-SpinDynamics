"""Collect results/bench (timed) and results/noise (convergence checks) into summary.json/.csv.

usage: py -3.13 summarize.py
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "results", "bench")
N = os.path.join(HERE, "results", "noise")


def load(path):
    with open(path) as f:
        return json.load(f)


rows = {}
for k in ("L", "C", "F"):
    reps = [load(p) for p in sorted(glob.glob(os.path.join(B, f"result_{k}_rep*.json")))]
    if not reps:
        continue
    r0 = reps[0]
    # physics must be identical between repetitions (deterministic)
    for r in reps[1:]:
        assert r["H_sw_minus_mT"] == r0["H_sw_minus_mT"] and r["H_sw_plus_mT"] == r0["H_sw_plus_mT"]
    fmr = load(os.path.join(B, f"fmr_{k}.json")) if os.path.exists(os.path.join(B, f"fmr_{k}.json")) else {}
    rows[k] = dict(
        grid=k, layers=r0["nz"], dz_nm=r0["dz_nm"], cells_total=r0["cells_total"],
        H_sw_plus_mT=r0["H_sw_plus_mT"], H_sw_minus_mT=r0["H_sw_minus_mT"], offset_mT=r0["offset_mT"],
        half_width_mT=r0["half_width_mT"], bracket_mT=max(r0["bracket_plus_mT"], r0["bracket_minus_mT"]),
        stray_P_mT=r0["remanence"]["P"]["stray_avg_mT"][2], stray_AP_mT=r0["remanence"]["AP"]["stray_avg_mT"][2],
        mz_free_P=r0["remanence"]["P"]["m_free"][2],
        loop_wall_s=[r["wall_total_s"] for r in reps], loop_bb_steps=r0["bb_steps_total"],
        loop_relaxations=r0["relaxations"],
        fmr_f_GHz=fmr.get("f_GHz"), fmr_tau_ns=fmr.get("tau_ns"), fmr_rk45_steps=fmr.get("rk45_steps"),
        fmr_wall_s=fmr.get("wall_total_s"))
    sm = np.load(os.path.join(B, f"{k}_rep1_stray_map_P.npy"))[..., 2]
    rows[k]["_map"] = sm

if "F" in rows:
    F = rows["F"]
    disk = np.abs(F["_map"]) > 0           # stray field is nonzero on every disk cell
    for k, r in rows.items():
        for q in ("H_sw_plus_mT", "H_sw_minus_mT", "offset_mT", "stray_P_mT", "stray_AP_mT", "fmr_f_GHz"):
            if r.get(q) is not None and F.get(q) is not None:
                r[f"err_{q}"] = r[q] - F[q]
        d = (r["_map"] - F["_map"])[disk]
        r["stray_map_rms_diff_vs_F_mT"] = float(np.sqrt(np.mean(d ** 2)))
        r["stray_map_max_diff_vs_F_mT"] = float(np.max(np.abs(d)))
        r["cells_ratio_F_over"] = F["cells_total"] / r["cells_total"]
        r["loop_wall_ratio_F_over"] = float(np.median(F["loop_wall_s"]) / np.median(r["loop_wall_s"]))
        if r.get("fmr_wall_s") and F.get("fmr_wall_s"):
            r["fmr_wall_ratio_F_over"] = F["fmr_wall_s"] / r["fmr_wall_s"]

# noise floor: same grid, changed numerical settings
noise = {}
for k in ("L", "C", "F"):
    base = rows.get(k)
    if base is None:
        continue
    for tag in ("dm1e-6", "dm1e-7", "dm1e-8", "step5"):
        p = os.path.join(N, f"result_{k}_{tag}.json")
        if os.path.exists(p):
            r = load(p)
            noise[f"{k}_{tag}"] = dict(
                dH_sw_plus_mT=r["H_sw_plus_mT"] - base["H_sw_plus_mT"],
                dH_sw_minus_mT=r["H_sw_minus_mT"] - base["H_sw_minus_mT"],
                doffset_mT=r["offset_mT"] - base["offset_mT"],
                dstray_P_mT=r["remanence"]["P"]["stray_avg_mT"][2] - base["stray_P_mT"])
    p = os.path.join(N, f"fmr_{k}_tight.json")
    if os.path.exists(p) and base.get("fmr_f_GHz") is not None:
        noise[f"{k}_fmr_tight"] = dict(df_GHz=load(p)["f_GHz"] - base["fmr_f_GHz"])

for r in rows.values():
    r.pop("_map", None)
json.dump(dict(rows=rows, noise=noise), open(os.path.join(HERE, "results", "summary.json"), "w"), indent=1)
cols = ["grid", "layers", "cells_total", "H_sw_plus_mT", "H_sw_minus_mT", "offset_mT", "stray_P_mT",
        "fmr_f_GHz", "err_H_sw_plus_mT", "err_H_sw_minus_mT", "err_offset_mT", "err_stray_P_mT",
        "stray_map_rms_diff_vs_F_mT", "err_fmr_f_GHz", "loop_wall_s", "fmr_wall_s", "fmr_rk45_steps"]
with open(os.path.join(HERE, "results", "summary.csv"), "w") as f:
    f.write(",".join(cols) + "\n")
    for k in ("L", "C", "F"):
        if k in rows:
            r = rows[k]
            f.write(",".join(str(r.get(c)).replace(",", ";") for c in cols) + "\n")
print(json.dumps(dict(rows=rows, noise=noise), indent=1))
