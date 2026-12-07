"""Fig. 6a old (pre-fix, stt_regen_20261201 = manuscript, bit-identical) vs new
(fdd90d9) vs the diagnostic runs (405189c stride 3, stride-8 patch of 405189c). Writes fp_compare.csv (per point)
and fp_summary.csv (chi2, i(P=0.5) with 95 % parametric-bootstrap CI, dt-check).
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "stt_regen_20261201" / "out" / "stt_fp_compare.json"
NEW = HERE.parent / "batched_finite_T" / "out" / "stt_fp_compare.json"
S3 = HERE / "diag_405189c" / "out" / "stt_fp_compare.json"
S8 = HERE / "diag_405189c" / "out" / "diag_stride8" / "stt_fp_compare.json"
rng = np.random.default_rng(20261202)


def i_half(i, p):
    k = np.where(np.diff(np.sign(p - 0.5)) != 0)[0][0]
    return float(i[k] + (0.5 - p[k]) * (i[k + 1] - i[k]) / (p[k + 1] - p[k]))


def summ(d, nb=4000):
    i = np.array(d["i"]); P = np.array(d["P_sim"]); N = d["N"]
    bs = []
    for _ in range(nb):
        try:
            bs.append(i_half(i, rng.binomial(N, P) / N))
        except IndexError:
            pass
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(chi2=d["chi2"], dof=d["dof"], i_half_sim=d["i_half_sim"], ci_lo=lo, ci_hi=hi,
                i_half_fp=d["i_half_fp"], T0=d["T0_threshold"]["i_first_switch"],
                dt_check_P=d["dt_check"]["P_sim"], dt_check_fp=d["dt_check"]["P_fp_fine"],
                commit=d.get("provenance", {}).get("source_commit", "?"),
                host=d.get("provenance", {}).get("host", "?"))


recs = {"old_prefix": json.loads(OLD.read_text()), "new_fdd90d9": json.loads(NEW.read_text())}
for k, p in (("diag_405189c_stride3", S3), ("diag_stride8_patch", S8)):
    if p.exists():
        recs[k] = json.loads(p.read_text())
S = {k: summ(v) for k, v in recs.items()}
with open(HERE / "fp_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["record", "commit", "host", "chi2", "dof", "i_half_sim", "ci95_lo", "ci95_hi",
                "i_half_fp", "T0_first_switch", "dtcheck_P_sim(dt=2e-14)", "dtcheck_max_abs_z_vs_FP"])
    for k, s in S.items():
        N = recs[k]["N"]
        z = [(a - b) / np.sqrt(max(b * (1 - b), 1e-12) / N) for a, b in zip(s["dt_check_P"], s["dt_check_fp"])]
        w.writerow([k, s["commit"][:12], s["host"], f"{s['chi2']:.2f}", s["dof"], f"{s['i_half_sim']:.4f}",
                    f"{s['ci_lo']:.4f}", f"{s['ci_hi']:.4f}", f"{s['i_half_fp']:.4f}", s["T0"],
                    " ".join(f"{x:.4f}" for x in s["dt_check_P"]), f"{max(abs(np.array(z))):.2f}"])
        print(k, f"chi2={s['chi2']:.2f}/{s['dof']}  i_half={s['i_half_sim']:.4f} "
                 f"[{s['ci_lo']:.4f},{s['ci_hi']:.4f}] FP={s['i_half_fp']:.4f}  T0={s['T0']}  "
                 f"dt-check max|z|={max(abs(np.array(z))):.2f}")
o, n = recs["old_prefix"], recs["new_fdd90d9"]
N = n["N"]
with open(HERE / "fp_compare.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["i", "P_fp", "P_old", "P_new", "z_new_vs_fp", "z_new_vs_old"])
    zs = []
    for i, pf, po, pn, zf in zip(n["i"], n["P_fp"], o["P_sim"], n["P_sim"], n["z"]):
        pp = (po + pn) / 2
        z = (pn - po) / np.sqrt(max(pp * (1 - pp), 1e-12) * 2 / N)
        zs.append(z)
        w.writerow([i, f"{pf:.4f}", f"{po:.4f}", f"{pn:.4f}", f"{zf:.2f}", f"{z:.2f}"])
print(f"new vs old per point: chi2 = {np.sum(np.square(zs)):.1f} for {len(zs)} points, max|z| = {max(map(abs, zs)):.2f}")
