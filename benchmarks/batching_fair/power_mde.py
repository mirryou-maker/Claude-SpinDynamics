"""Minimum detectable difference (MDE) of the P_sw accuracy comparison.

Used for the power statement of Supplementary Section S10 ("smallest
difference these sample sizes detect with 80% power") and main-text Results.

Records read (switching probability P_sw and trial count n per current J):
  batched  : benchmarks/batched_finite_T/out/psw_acc/psw_csd_batched.json      (float64)
             benchmarks/batched_finite_T/out/psw_acc/psw_csd_batched_f32.json  (float32)
  singles  : benchmarks/batched_finite_T/out/psw_acc/psw_csd_singles.json      (Claude-SD R=1)
  mumax3   : benchmarks/batching_fair/results/psw_mx3_singles_N96.json         (isolated mumax3)

Per current (two independent binomial proportions, normal approximation,
standard errors evaluated at the observed proportions):

    MDE_J = (z_{1-alpha/2} + z_{power}) * sqrt(p_b(1-p_b)/n_b + p_r(1-p_r)/n_r)

with alpha = 0.05 (two-sided), power = 0.80, p_b/n_b the batched run and
p_r/n_r the reference.

Common shift (the same difference delta at all three currents, tested with
the inverse-variance weighted mean of the three differences):

    MDE_common = (z_{1-alpha/2} + z_{power}) / sqrt(sum_J 1/var_J),
    var_J = p_b(1-p_b)/n_b + p_r(1-p_r)/n_r.

Output: power_mde.json next to this script (ranges over the float64 and
float32 batched runs).

Run:  python benchmarks/batching_fair/power_mde.py
"""
import json
import math
import pathlib
from statistics import NormalDist

HERE = pathlib.Path(__file__).resolve().parent
BENCH = HERE.parent
FILES = {
    "batched_f64": BENCH / "batched_finite_T/out/psw_acc/psw_csd_batched.json",
    "batched_f32": BENCH / "batched_finite_T/out/psw_acc/psw_csd_batched_f32.json",
    "singles": BENCH / "batched_finite_T/out/psw_acc/psw_csd_singles.json",
    "mumax3": BENCH / "batching_fair/results/psw_mx3_singles_N96.json",
}
ALPHA, POWER = 0.05, 0.80
K = NormalDist().inv_cdf(1 - ALPHA / 2) + NormalDist().inv_cdf(POWER)


def load(path):
    d = json.loads(path.read_text())["by_J"]
    return {float(J): (v["P_sw"], v["n"]) for J, v in d.items()}


def var(p, n):
    return p * (1 - p) / n


data = {k: load(p) for k, p in FILES.items()}
out = {"alpha_two_sided": ALPHA, "power": POWER, "k_factor": K,
       "files": {k: str(p.relative_to(BENCH.parent)).replace("\\", "/")
                 for k, p in FILES.items()},
       "comparisons": {}}
for b in ("batched_f64", "batched_f32"):
    for r in ("singles", "mumax3"):
        per_J, inv = {}, 0.0
        for J in sorted(data[b]):
            (pb, nb), (pr, nr) = data[b][J], data[r][J]
            v = var(pb, nb) + var(pr, nr)
            per_J[f"{J:.3e}"] = {"p_batched": pb, "n_batched": nb,
                                 "p_ref": pr, "n_ref": nr,
                                 "mde": K * math.sqrt(v)}
            inv += 1.0 / v
        out["comparisons"][f"{b}_vs_{r}"] = {
            "per_J": per_J,
            "mde_min": min(x["mde"] for x in per_J.values()),
            "mde_max": max(x["mde"] for x in per_J.values()),
            "mde_common_shift": K / math.sqrt(inv),
        }

summary = {}
for r in ("singles", "mumax3"):
    c = [out["comparisons"][f"{b}_vs_{r}"] for b in ("batched_f64", "batched_f32")]
    summary[r] = {"per_current_range": [min(x["mde_min"] for x in c),
                                        max(x["mde_max"] for x in c)],
                  "common_shift_range": [min(x["mde_common_shift"] for x in c),
                                         max(x["mde_common_shift"] for x in c)]}
out["summary"] = summary
(HERE / "power_mde.json").write_text(json.dumps(out, indent=2))
for r, s in summary.items():
    print(f"vs {r:8s}: per current {s['per_current_range'][0]:.3f}-{s['per_current_range'][1]:.3f}; "
          f"common shift {s['common_shift_range'][0]:.3f}-{s['common_shift_range'][1]:.3f}")
