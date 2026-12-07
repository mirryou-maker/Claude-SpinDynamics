"""Compare field dumps: v1.1.0 GPU vs CPU, fixed GPU vs CPU, CPU v1.1.0 vs CPU fixed.

Errors are reported as max|dH| / Ms and rms|dH| / rms|H_cpu|, plus the
torque-relevant part: max |m x dH| / Ms.
"""
import numpy as np
from pathlib import Path

here = Path(__file__).parent
A = np.load(here / "field_v110.npz")
B = np.load(here / "field_fixed.npz")
C = np.load(here / "field_fixed_rho0.npz")
Ms = 8e5
keys = sorted({k.rsplit("|", 1)[0] for k in A.files})
lines = []
def P(s=""):
    print(s); lines.append(s)

def stats(m, Href, H):
    d = H - Href
    mx = np.abs(d).max() / Ms
    rr = np.sqrt((d ** 2).sum(-1).mean()) / max(np.sqrt((Href ** 2).sum(-1).mean()), 1e-30)
    tq = np.linalg.norm(np.cross(m, d), axis=-1).max() / Ms
    return mx, rr, tq

P("Field-level comparison (H in units of Ms = 800 kA/m). rel_rms = rms|dH|/rms|H_cpu|.")
P("v110 = main checkout build (7e56a24 sources, v1.1.0); fixed = Claude-SD-layered c303684 build;")
P("fixed_rho0 = same with MICROMAG_DEMAG_FAR_FIELD_RHO=0 (legacy pure-Newell kernels).")
P("")
P(f"{'grid|state':36s} | {'GPUv110 vs CPU: max/Ms  rel_rms  max|mxdH|/Ms':46s} | {'GPUfix vs CPU: max/Ms rel_rms':30s} | {'GPUfix(rho0) vs CPU':20s} | CPUv110 vs CPUfix(rho0)")
for k in keys:
    m = A[k + "|m"]
    a = stats(m, A[k + "|cpu"], A[k + "|gpu"])
    b = stats(m, B[k + "|cpu"], B[k + "|gpu"])
    c = stats(m, C[k + "|cpu"], C[k + "|gpu"])
    cc = np.abs(A[k + "|cpu"] - C[k + "|cpu"]).max() / Ms
    P(f"{k:36s} | {a[0]:10.2e} {a[1]:10.2e} {a[2]:12.2e}            | {b[0]:9.2e} {b[1]:9.2e}          | {c[0]:9.2e}            | {cc:9.2e}")
(here / "field_compare.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
