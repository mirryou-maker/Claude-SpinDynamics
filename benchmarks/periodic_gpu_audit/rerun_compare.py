"""Compare rerun_v110.npz (v1.1.0 build) with rerun_fixed.npz (c303684 build)."""
import json
import numpy as np
from pathlib import Path

here = Path(__file__).parent
A = np.load(here / "rerun_v110.npz"); B = np.load(here / "rerun_fixed.npz")
rep = {}
lines = []
def P(s=""):
    print(s); lines.append(s)

# Published NB19 values (notebooks/run_all_summary.json, rerun 2026-11)
P("NB19 (published: CPU vs GPU mz RMS = 3.81e-16, first 500 snapshots)")
for t, D in (("v110", A), ("fixed", B)):
    P(f"  {t:5s}: CPU vs GPU RMS = {float(D['nb19_rms']):.3e}  max|mz_gpu| = {np.abs(D['nb19_mz_gpu']).max():.3e}")
d = np.abs(A["nb19_mz_gpu"] - B["nb19_mz_gpu"]).max()
P(f"  max|mz_gpu(v110) - mz_gpu(fixed)| over all 500x128 samples = {d:.3e}")
sp = np.ptp(B["nb19_mz_gpu"], axis=1).max()
P(f"  spatial spread of mz at any time (fixed) = {sp:.3e}  (0 => m stays uniform; demag never acts)")
rep["nb19"] = dict(rms_v110=float(A["nb19_rms"]), rms_fixed=float(B["nb19_rms"]), max_diff=float(d), spatial_spread=float(sp))

P("\nNB18 physics (25 RK4 steps, uniform +x start, Hz = 80 kA/m)")
for k in sorted(x for x in A.files if x.startswith("nb18_")):
    d = np.abs(A[k] - B[k]).max()
    sp = np.ptp(B[k].reshape(-1, 3), axis=0).max()
    P(f"  {k:22s}: max|m(v110) - m(fixed)| = {d:.3e}; spatial spread = {sp:.3e}")
    rep[k] = dict(max_diff=float(d), spatial_spread=float(sp))

P("\nIllustrative demo (not a published result): periodic 64x64x1 film, random start, alpha=0.5, 0.1 ns RK4")
for t, D in (("v110", A), ("fixed", B)):
    dd = np.abs(D["demo_gpu"] - D["demo_cpu"]).max()
    mean = np.abs(D["demo_gpu"] - D["demo_cpu"]).mean()
    P(f"  {t:5s}: max|m_gpu - m_cpu| = {dd:.3e}   mean = {mean:.3e}")
    rep[f"demo_{t}"] = dict(max=float(dd), mean=float(mean))
P(f"  CPU result identical across builds: max diff = {np.abs(A['demo_cpu'] - B['demo_cpu']).max():.3e}")
(here / "rerun_compare.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
(here / "rerun_compare.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
