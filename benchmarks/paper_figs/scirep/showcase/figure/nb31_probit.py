"""Probit analysis of the NB31 comparison (Supplementary Section S10,
"Resolved free layer versus macrospin"). Reads mtj_switching_cache.json (written
by make_mtj_switching.py, same folder) and writes nb31_probit.json.

For each model (resolved 16x16 layer "mc", whole-layer macrospin "ma") the
binomial counts k = round(P * N) at J/Jc0 = Jf are fitted by maximum likelihood
with P = Phi((x - mu)/sigma), x = J/Jc0 (own Jc0 of the model). 95 % intervals
are percentile intervals of a parametric bootstrap (2000 resamples
k* ~ Bin(N, P_fit), refitted). Absolute values multiply by the model's Jc0,
which sets the simulated absolute currents exactly. Differences / ratios between
the two models use the two independent bootstrap sets paired by index.
The bootstrap does not include the resolution of Jc0 (0.01e12 A/m^2 grid):
the true T=0 switching current lies in (Jc0 - 0.01e12, Jc0], so a ratio
J50/Jc0 can be up to Jc0/(Jc0 - 0.01e12) - 1 higher than quoted.
No GPU. Run: python nb31_probit.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "mtj_switching_cache.json").read_text())
x = np.array(d["Jf"]); N = int(d["N"])
NBOOT = 2000


def nll(th, k):
    p = np.clip(norm.cdf((x - th[0]) / np.exp(th[1])), 1e-12, 1 - 1e-12)
    return -np.sum(k * np.log(p) + (N - k) * np.log(1 - p))


def fit(k):
    best = None
    for s0 in (0.01, 0.03, 0.06):
        r = minimize(nll, [x[np.argmin(abs(k / N - .5))], np.log(s0)], args=(k,), method="Nelder-Mead",
                     options=dict(xatol=1e-9, fatol=1e-11, maxiter=5000))
        best = r if best is None or r.fun < best.fun else best
    return best.x[0], np.exp(best.x[1])


rng = np.random.default_rng(31)
res, boots = {}, {}
for lab, key, jc in (("resolved", "P_mc", d["Jc0_mc"]), ("macrospin", "P_ma", d["Jc0_ma"])):
    k = np.round(np.array(d[key]) * N).astype(int)
    mu, sg = fit(k)
    pf = norm.cdf((x - mu) / sg)
    bs = np.array([fit(rng.binomial(N, pf)) for _ in range(NBOOT)])
    boots[lab] = (bs, jc)
    ci = lambda a: [float(v) for v in np.percentile(a, [2.5, 97.5])]
    res[lab] = dict(Jc0=jc, counts=k.tolist(),
                    J50_over_Jc0=float(mu), J50_over_Jc0_ci=ci(bs[:, 0]),
                    sigma_over_Jc0=float(sg), sigma_over_Jc0_ci=ci(bs[:, 1]),
                    J50_abs_e12=float(mu * jc / 1e12), J50_abs_e12_ci=ci(bs[:, 0] * jc / 1e12),
                    sigma_abs_e12=float(sg * jc / 1e12), sigma_abs_e12_ci=ci(bs[:, 1] * jc / 1e12),
                    Jc0_resolution_max_ratio_shift=float(jc / (jc - 0.01e12) - 1))
(br, jr), (bm, jm) = boots["resolved"], boots["macrospin"]
R, M = res["resolved"], res["macrospin"]
cmp = dict(
    J50_over_Jc0_diff=R["J50_over_Jc0"] - M["J50_over_Jc0"],
    J50_over_Jc0_diff_ci=[float(v) for v in np.percentile(br[:, 0] - bm[:, 0], [2.5, 97.5])],
    J50_abs_ratio=R["J50_abs_e12"] / M["J50_abs_e12"],
    J50_abs_ratio_ci=[float(v) for v in np.percentile(br[:, 0] * jr / (bm[:, 0] * jm), [2.5, 97.5])],
    sigma_over_Jc0_ratio_ma_over_mc=M["sigma_over_Jc0"] / R["sigma_over_Jc0"],
    sigma_over_Jc0_ratio_ci=[float(v) for v in np.percentile(bm[:, 1] / br[:, 1], [2.5, 97.5])],
    sigma_abs_ratio_ma_over_mc=M["sigma_abs_e12"] / R["sigma_abs_e12"],
    sigma_abs_ratio_ci=[float(v) for v in np.percentile(bm[:, 1] * jm / (br[:, 1] * jr), [2.5, 97.5])])
out = dict(source="mtj_switching_cache.json", N_per_point=N, n_boot=NBOOT, seed=31,
           N_prism=d["N_prism"], K_eff=d["K_eff"], resolved=R, macrospin=M, comparison=cmp)
(HERE / "nb31_probit.json").write_text(json.dumps(out, indent=1))
for lab in ("resolved", "macrospin"):
    r = res[lab]
    print(f"{lab:9s} Jc0={r['Jc0']/1e12:.2f}e12  J50/Jc0={r['J50_over_Jc0']:.3f} {np.round(r['J50_over_Jc0_ci'],3)}"
          f"  sigma={r['sigma_over_Jc0']:.3f} {np.round(r['sigma_over_Jc0_ci'],3)}"
          f"  J50={r['J50_abs_e12']:.4f}e12 {np.round(r['J50_abs_e12_ci'],4)}"
          f"  sigma_abs={r['sigma_abs_e12']:.4f}e12 {np.round(r['sigma_abs_e12_ci'],4)}")
print(json.dumps(cmp, indent=1))
