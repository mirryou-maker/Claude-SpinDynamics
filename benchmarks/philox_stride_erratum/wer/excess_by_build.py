"""Per-run statistic: mean over t >= 3 ns of (WE estimate / FP - 1), 1.5 J_c0,
dt = 1e-13. Runs pooled per build (stride 1 = 36b9c95/manuscript, stride 3 =
405189c, stride 8 = fdd90d9 and the identical stride-8 patch); Welch t-test
between builds. -> ../excess_i15_by_build.csv"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
H = Path(__file__).resolve().parent
MW = H.parent.parent / "batched_finite_T" / "wer"   # fdd90d9 records
fp = pd.read_csv(MW / "results/fpref.csv"); fp = fp[np.isclose(fp.i, 1.5)].set_index("t_ns")
def runs(p, calib=False):
    d = pd.read_csv(p)
    if calib:
        d = d[(d.method == "weighted_ensemble") & np.isclose(d.i, 1.5) & np.isclose(d.dt, 1e-13, rtol=1e-6, atol=0)]
    d = d[d.t_ns >= 3.0].copy()
    d["r"] = d["mean"].values / fp.loc[d.t_ns, "wer_fp_extrap"].values - 1
    return d.groupby("seed").r.mean().values
S = {
 "stride1 (36b9c95, manuscript bug)": [runs(H.parent.parent / "wer_splitting/results/calib.csv", True),
                                       runs(H.parent / "diag_405189c/wer/results_extra/prefix_36b9c95.csv"),
                                       runs(H / "results_extra/prefix_36b9c95_s6000.csv")],
 "stride3 (405189c)": [runs(H.parent / "diag_405189c/wer/results/calib.csv", True),
                       runs(H.parent / "diag_405189c/wer/results_extra/fixed_405189c.csv")],
 "stride8 (fdd90d9)": [runs(H / "results_extra/calib_fdd90d9_batched_finite_T.csv", True), runs(H / "results_extra/fixed_fdd90d9.csv"),
                       runs(H / "results_extra/fixed_fdd90d9_s6000.csv")],
}
rows = []; allr = {}
for k, v in S.items():
    x = np.concatenate(v); allr[k] = x
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    rows.append(dict(build=k, runs=len(x), mean_excess_pct=100 * m, se_pct=100 * se,
                     ci95_lo=100 * (m - stats.t.ppf(.975, len(x) - 1) * se), ci95_hi=100 * (m + stats.t.ppf(.975, len(x) - 1) * se),
                     z_vs_FP=m / se))
    print(f"{k:36s} n={len(x)}  excess {100*m:+.2f}% +- {100*se:.2f}%  (z vs FP {m/se:+.2f})")
k = list(allr)
for a, b in ((k[0], k[2]), (k[0], k[1]), (k[1], k[2])):
    t, p = stats.ttest_ind(allr[a], allr[b], equal_var=False)
    print(f"{a} vs {b}: Welch t = {t:.2f}, p = {p:.3g}")
    rows.append(dict(build=f"{a} vs {b}", runs=None, mean_excess_pct=100 * (allr[a].mean() - allr[b].mean()), z_vs_FP=t, se_pct=p))
pd.DataFrame(rows).to_csv(H.parent / "excess_i15_by_build.csv", index=False, float_format="%.4g")
