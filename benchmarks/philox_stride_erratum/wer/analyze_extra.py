"""1.5 J_c0, dt = 1e-13 WER excess across builds (36b9c95 stride 1 = manuscript
bug, 405189c stride 3, stride-8 diag, fdd90d9 stride 8): pooled 8 WE runs (new
seeds 5000-5007) vs the FP reference. Also the manuscript calib record
(seeds 1000+..., stride 1, Windows) for reference.
Usage: python analyze_extra.py <csv> [<csv> ...]  -> ../excess_i15_builds.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
fp = pd.read_csv(HERE.parent.parent / "batched_finite_T" / "wer" / "results" / "fpref.csv")
fp = fp[np.isclose(fp.i, 1.5)].set_index("t_ns")
rows = []
def pooled(tag, g):
    for t, h in g.groupby("t_ns"):
        k = len(h); m = h["mean"].mean(); s = h["mean"].std(ddof=1) / np.sqrt(k)
        f, fe = fp.loc[t, "wer_fp_extrap"], fp.loc[t, "fp_err"]
        rows.append(dict(build=tag, t_ns=t, runs=k, fp=f, pooled=m, ratio=m / f,
                         z=(m - f) / np.sqrt(s**2 + fe**2)))
for p in sys.argv[1:]:
    d = pd.read_csv(p)
    if "tag" in d:
        pooled(d.tag.iloc[0], d)
    else:   # manuscript calib.csv
        d = d[(d.method == "weighted_ensemble") & np.isclose(d.i, 1.5) & np.isclose(d.dt, 1e-13, rtol=1e-6, atol=0)]
        pooled(f"calib_stage({p})", d)
r = pd.DataFrame(rows)
r.to_csv(HERE.parent / "excess_i15_builds.csv", index=False, float_format="%.5g")
for b, g in r.groupby("build", sort=False):
    t = g[g.t_ns >= 3.0]
    print(f"{b:40s} t>=3ns ratio {t.ratio.min():.3f}-{t.ratio.max():.3f}  mean excess {100*(t.ratio.mean()-1):+.1f}%  max|z| {t.z.abs().max():.2f}  sum z {t.z.sum():+.1f}")
