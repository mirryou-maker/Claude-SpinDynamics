"""Per-point old (pre-fix) vs new pooled 8-run WER estimates (summary_calib.csv):
z = (new - old) / sqrt(sem_old^2 + sem_new^2). Writes ../wer_pooled_old_vs_new.csv."""
import sys
import numpy as np, pandas as pd
o = pd.read_csv("../../wer_splitting/results/summary_calib.csv")
n = pd.read_csv("results_extra/summary_calib_fdd90d9_batched_finite_T.csv")  # pre-v1.3.2 copy
k = ["method", "dt", "i", "t_ns"]
m = o.merge(n, on=k, suffixes=("_old", "_new"))
m["z_new_vs_old"] = (m.pooled_new - m.pooled_old) / np.sqrt(m.pooled_sem_old**2 + m.pooled_sem_new**2)
cols = k + ["fp_old", "pooled_ratio_old", "z_pooled_old", "pooled_ratio_new", "z_pooled_new", "z_new_vs_old"]
m[cols].to_csv("../wer_pooled_old_vs_new.csv", index=False, float_format="%.4g")
pd.set_option("display.width", 200)
print(m[cols].to_string(index=False))
for (me, dt, i), g in m.groupby(["method", "dt", "i"]):
    chi2 = float((g.z_new_vs_old**2).sum())
    print(f"{me} dt={dt:g} i={i}: chi2(new vs old) = {chi2:.1f} / {len(g)}  max|z| {g.z_new_vs_old.abs().max():.2f}")
