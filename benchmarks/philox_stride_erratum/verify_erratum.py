"""Checks of the comparison numbers in README.md of this folder (records of
the batched finite-temperature results computed with builds 36b9c95 and
405189c, against the fdd90d9 records in ../batched_finite_T/). Recomputed from
the raw records. Writes verify_erratum.csv and prints mismatches.
Run: D:/anaconda3/python.exe verify_erratum.py (no GPU, < 1 min).
"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
from scipy.stats import norm

H = Path(__file__).resolve().parent          # philox_stride_erratum
B = H.parent                                 # benchmarks
M = B / "batched_finite_T"                   # fdd90d9 records
ROWS = []


def chk(sec, item, claimed, computed):
    ROWS.append(dict(section=sec, item=item, claimed=claimed, computed=computed, ok=str(claimed) == str(computed)))


def f(x, d):
    return f"{x:.{d}f}"


# ---------------------------------------------------------------- 1. Fig. 6a, fdd90d9 vs 36b9c95 record
new = json.loads((M / "out/stt_fp_compare.json").read_text())
old = json.loads((B / "stt_regen_20261201/out/stt_fp_compare.json").read_text())
Ps = np.array(new["P_sim"]); N = new["N"]
po = np.array(old["P_sim"]); pp = (po + Ps) / 2
zo = (Ps - po) / np.sqrt(pp * (1 - pp) * 2 / N)
chk("1", "new vs old per point chi2", "25.7", f(np.sum(zo ** 2), 1))
chk("1", "new vs old per point max|z|", "2.23", f(np.max(np.abs(zo)), 2))
chk("1", "old record chi2 (manuscript)", "21.0", f(old["chi2"], 1))

# ---------------------------------------------------------------- 3. excess by build (1.5 Jc0, dt = 1e-13 s)
ref = pd.read_csv(M / "wer/results/fpref.csv")
fpi = ref[np.isclose(ref.i, 1.5)].set_index("t_ns")


def runs(p, calib=False):
    d = pd.read_csv(p)
    if calib:
        d = d[(d.method == "weighted_ensemble") & np.isclose(d.i, 1.5) & np.isclose(d.dt, 1e-13, rtol=1e-6, atol=0)]
    d = d[d.t_ns >= 3.0].copy()
    d["r"] = d["mean"].values / fpi.loc[d.t_ns, "wer_fp_extrap"].values - 1
    return d.groupby("seed").r.mean().values


S1 = [runs(B / "wer_splitting/results/calib.csv", True), runs(H / "diag_405189c/wer/results_extra/prefix_36b9c95.csv"),
      runs(H / "wer/results_extra/prefix_36b9c95_s6000.csv")]
S3 = [runs(H / "diag_405189c/wer/results/calib.csv", True), runs(H / "diag_405189c/wer/results_extra/fixed_405189c.csv")]
# calib.csv of batched_finite_T as of data tag paper-data-v1.3.1-r1 (fdd90d9 build); the
# batched_finite_T copy was rerun at v1.3.2, so the diagnostic keeps its own copy.
S8 = [runs(H / "wer/results_extra/calib_fdd90d9_batched_finite_T.csv", True), runs(H / "wer/results_extra/fixed_fdd90d9.csv"),
      runs(H / "wer/results_extra/fixed_fdd90d9_s6000.csv")]
for lab, S, cm, cs, cz, cn in (("stride1", S1, "+2.5", "1.1", "+2.25", "24"), ("stride3", S3, "-0.9", "1.1", "-0.77", "16"),
                               ("stride8", S8, "-0.7", "1.1", "-0.62", "24")):
    a = np.concatenate(S); m = a.mean(); se = a.std(ddof=1) / np.sqrt(len(a))
    chk("3/9", f"{lab} runs", cn, str(len(a)))
    chk("3/9", f"{lab} mean excess %", cm, f"{100 * m:+.1f}")
    chk("3/9", f"{lab} SE %", cs, f"{100 * se:.1f}")
    chk("3", f"{lab} z vs FP", cz, f"{m / se:+.2f}")
chk("3", "stride1 per-set means %", "+3.9/+2.2/+1.3", "/".join(f"{100 * s.mean():+.1f}" for s in S1))
chk("3", "stride8 per-set means %", "+0.6/-2.3/-0.4", "/".join(f"{100 * s.mean():+.1f}" for s in S8))
t, p = stats.ttest_ind(np.concatenate(S1), np.concatenate(S8), equal_var=False)
chk("3", "Welch stride1 vs 8 t", "2.04", f(t, 2)); chk("3", "Welch stride1 vs 8 p", "0.047", f(p, 3))
t, p = stats.ttest_ind(np.concatenate(S3), np.concatenate(S8), equal_var=False)
chk("3", "Welch stride3 vs 8 p", "0.91", f(p, 2))
o15 = pd.read_csv(B / "wer_splitting/results/summary_calib.csv")
o15 = o15[(o15.method == "weighted_ensemble") & np.isclose(o15.i, 1.5) & np.isclose(o15.dt, 1e-13, rtol=1e-6, atol=0)]
chk("3", "manuscript (old) excess t>=3ns max %", "4.9", f(100 * (o15[o15.t_ns >= 3].pooled_ratio.max() - 1), 1))


# ---------------------------------------------------------------- 4. NB32 64x64 dt sensitivity, 36b9c95 vs fdd90d9
pre64r = json.loads((B / "stt_regen_20261201/out/mesh/sweep_n64_dt1.250e-14_J0.230.json").read_text())
pre64h = json.loads((B / "stt_regen_20261201/out/mesh/sweep_n64_dt6.250e-15_J0.230.json").read_text())
chk("4", "pre-fix 64x64 J=0.23 P rule / dt/2", "0.27 / 0.51",
    f"{pre64r['n_sw'] / pre64r['N']:.2f} / {pre64h['n_sw'] / pre64h['N']:.2f}")
chk("4", "pre-fix commit", "36b9c95", pre64h["provenance"]["source_commit"][:7])

# ---------------------------------------------------------------- 6. layered S12, 36b9c95-era record


def pv(k):
    n = np.array(L[k]["nsw"][-1]); R = L[k]["R_per"]; p = n / R
    return p, np.sqrt(np.maximum(p * (1 - p), 0.25 / R) / R), R


def chi2p(a, b):
    pa, _, Ra = pv(a); pb, _, Rb = pv(b)
    pp = (pa * Ra + pb * Rb) / (Ra + Rb); se = np.sqrt(np.maximum(pp * (1 - pp), 1e-4) * (1 / Ra + 1 / Rb))
    c = float((((pa - pb) / se) ** 2).sum()); return c, float(stats.chi2.sf(c, len(pa)))


L = json.loads((M / "layered/psw_results.json").read_text())
J = np.array(L["uniform 3nm x1"]["J"])
Lold = json.loads((H / "layered_psw_check_prefix/psw_results.json").read_text())
L = Lold
c, p = chi2p("layered (1,2)", "uniform 1nm x3")
chk("6", "pre-fix (old record) layered vs uniform 1x3 chi2", "67", f"{c:.0f}")
Wold = {}
for k in ("uniform 3nm x1", "uniform 0.5nm x6"):
    p_, se_, _ = pv(k)
    (j50, w), _c = curve_fit(lambda x, a, b: norm.cdf((np.log(x) - np.log(a)) / b), J, p_, p0=[8e11, 0.5],
                             sigma=se_, absolute_sigma=True)
    Wold[k] = w
chk("6", "pre-fix width 1 layer -> 6 layers", "0.29 -> 0.72", f"{Wold['uniform 3nm x1']:.2f} -> {Wold['uniform 0.5nm x6']:.2f}")

# ---------------------------------------------------------------- README extras
oc = pd.read_csv(B / "wer_splitting/results/summary_calib.csv")
o15z = oc[(oc.method == "weighted_ensemble") & np.isclose(oc.i, 1.5) & np.isclose(oc.dt, 1e-13, rtol=1e-6, atol=0)
          & (oc.t_ns >= 3)]
chk("R", "36b9c95 1.5 Jc0 dt=1e-13 t>=3 ns max|z|", "3.36", f(o15z.z_pooled.abs().max(), 2))
ofx = oc[(oc.method == "roy_splitting") & np.isclose(oc.i, 2)]
chk("R", "36b9c95 fixed threshold 2 Jc0 pooled/FP", "0.969--1.150",
    f"{ofx.pooled_ratio.min():.3f}--{ofx.pooled_ratio.max():.3f}")
po = pd.read_csv(H / "wer_pooled_old_vs_new.csv")
pf = po[(po.method == "roy_splitting") & np.isclose(po.i, 2)]
c = float((pf.z_new_vs_old ** 2).sum())
chk("R", "fixed threshold 2 Jc0 new vs old chi2 / points / p", "23.4/15 0.08",
    f"{c:.1f}/{len(pf)} {stats.chi2.sf(c, len(pf)):.2f}")
ms = pd.read_csv(H / "mesh_summary.csv").set_index("label")
chk("R", "36b9c95 rule-dt J50 8/16/32/64", "0.2986/0.2617/0.2427/0.2408",
    "/".join(f"{ms.loc[f'prefix(36b9c95) n={n} dt={dt:.3e}', 'J50_probit_e12']:.4f}"
             for n, dt in ((8, 2e-13), (16, 2e-13), (32, 5e-14), (64, 1.25e-14))))
pa = pd.read_csv(H / "psw_acc_compare.csv")
r = pa[(pa.set == "new") & (pa.run == "batched_f32") & np.isclose(pa.J, 2.6e11)].iloc[0]
ro = pa[(pa.set == "old") & (pa.run == "batched_f32") & np.isclose(pa.J, 2.6e11)].iloc[0]
chk("R", "f32 batched J=2.6e11 old -> new (z)", "0.500 -> 0.410 (-2.04)", f"{ro.P:.3f} -> {r.P:.3f} ({r.z_new_vs_old:.2f})")

with open(H / "verify_erratum.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["section", "item", "claimed", "computed", "ok"])
    w.writeheader(); w.writerows(ROWS)
bad = [r for r in ROWS if not r["ok"]]
print(f"{len(ROWS)} checks, {len(bad)} mismatches")
for r in bad:
    print(f"  MISMATCH [{r['section']}] {r['item']}: claimed {r['claimed']!r}, computed {r['computed']!r}")
