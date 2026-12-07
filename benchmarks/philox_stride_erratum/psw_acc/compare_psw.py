"""Batching accuracy check (SI S10, main l.437-442): old (pre-fix) vs new P_sw
and the two-proportion z-tests quoted in the manuscript. mumax3 records are
unaffected by the fix and reused from benchmarks/batching_fair/results/.
Writes ../psw_acc_compare.csv.
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BF = HERE.parent.parent / "batching_fair"
NEW = HERE.parent.parent / "batched_finite_T" / "out" / "psw_acc"


def load(p):
    d = json.loads(Path(p).read_text())
    return {float(J): (v["n"], v["P_sw"]) for J, v in d["by_J"].items()}


def z(a, b):
    (n1, p1), (n2, p2) = a, b
    pp = (n1 * p1 + n2 * p2) / (n1 + n2)
    return (p1 - p2) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))


old = dict(batched_f64=load(BF / "results/psw_csd_batched.json"),
           singles_f64=load(BF / "results/psw_csd_singles.json"),
           batched_f32=load(BF / "results_f32/psw_csd_batched_f32.json"))
mx = load(BF / "results/psw_mx3_singles_N96.json")
tiled = load(BF / "results/psw_mx3_tiled_g16_R256.json")
new = {}
for k, f in (("batched_f64", "psw_csd_batched.json"), ("singles_f64", "psw_csd_singles.json"),
             ("batched_f32", "psw_csd_batched_f32.json")):
    if (NEW / f).exists():
        new[k] = load(NEW / f)
Js = sorted(mx)
rows = []
for tag, S in (("old", old), ("new", new)):
    for k, v in S.items():
        for J in Js:
            r = dict(set=tag, run=k, J=J, n=v[J][0], P=round(v[J][1], 4),
                     z_vs_mx3=round(z(v[J], mx[J]), 2), z_vs_mx3_tiled_g1=round(z(v[J], tiled[J]), 2))
            if k != "singles_f64" and "singles_f64" in S:
                r["z_vs_singles"] = round(z(v[J], S["singles_f64"][J]), 2)
            if tag == "new" and k in old:
                r["z_new_vs_old"] = round(z(v[J], old[k][J]), 2)
            rows.append(r)
keys = ["set", "run", "J", "n", "P", "z_vs_singles", "z_vs_mx3", "z_vs_mx3_tiled_g1", "z_new_vs_old"]
with open(HERE.parent / "psw_acc_compare.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow(r)
for tag in ("old", "new"):
    for k in ("batched_f64", "batched_f32", "singles_f64"):
        rr = [r for r in rows if r["set"] == tag and r["run"] == k]
        if not rr:
            continue
        ps = " ".join(f"{r['P']:.3f}" for r in rr)
        zs = max(abs(r.get("z_vs_singles", 0)) for r in rr)
        zm = max(abs(r["z_vs_mx3"]) for r in rr)
        zo = max((abs(r.get("z_new_vs_old", 0)) for r in rr), default=0)
        print(f"{tag:3s} {k:12s} P = {ps}   max|z| vs singles {zs:.2f}  vs mx3 {zm:.2f}  new-vs-old {zo:.2f}")
