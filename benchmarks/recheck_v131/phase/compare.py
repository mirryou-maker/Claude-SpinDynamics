"""Compare the v1.3.1 phase-diagram recheck with mumax3 and with the v1.3.0 Claude-SD results
(the numbers quoted in the SI). Writes summary_v131.json next to this file."""
import json, pathlib
import numpy as np
H = pathlib.Path(__file__).resolve().parent
B = H.parent.parent
def cls(q): q = abs(q); return 0 if q < 0.3 else (1 if q < 0.7 else 2)
def stats(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    d = np.abs(a - b)
    return {"class_match": int(sum(cls(x) == cls(y) for x, y in zip(a, b))),
            "dQ_lt_0.05": int((d < 0.05).sum()), "median_dQ": float(np.median(d)), "max_dQ": float(d.max())}
out = {}
# dynamics
new = np.array([json.load(open(H / f"phase_dyn_cs_{i}_seedmx3.json"))["cs"] for i in range(8)])
old = np.array([json.load(open(B / f"recheck_72ab9b3/phase_dyn/phase_dyn_cs_{i}_seedmx3.json"))["cs"] for i in range(8)])
mx = np.array([json.load(open(B / f"recheck_72ab9b3/phase_dyn/mumax3_phase_dyn_mx_{i}_jul25.json"))["mx"] for i in range(8)])
out["dyn_v131_vs_mumax3"] = stats(new, mx)
out["dyn_v130_vs_mumax3"] = stats(old, mx)
out["dyn_v131_vs_v130"] = stats(new, old)
# minimization / relax
def q(js, kind): return np.array([r["Q"] for r in js[kind]["rows"]])
# Reference as in the SI: mumax3 Minimize() final states, Q from the same second-order
# central-difference estimator (cache mx_min); the rows' "Q_mumax3" is informational only.
MX_MIN = np.array(json.load(open(H / "mumax3_minimize_phase_cache_20260725.json"))["mx_min"]).ravel()
def qm(js, kind): return MX_MIN
n64 = json.load(open(H / "phase_v131_mx3seed_f64.json")); n32 = json.load(open(H / "phase_v131_mx3seed_f32.json"))
o64 = json.load(open(B / "basin_audit/phase_bb_v130_mx3seed_f64.json")); o32 = json.load(open(B / "basin_audit/phase_bb_v130_mx3seed_f32.json"))
orl = json.load(open(B / "basin_audit/phase_a24ab7f_mx3seed_f64.json"))
out["bb_f64_v131_vs_mumax3"] = stats(q(n64, "bb"), qm(n64, "bb"))
out["bb_f32_v131_vs_mumax3"] = stats(q(n32, "bb"), qm(n32, "bb"))
out["bb_f64_v130_vs_mumax3"] = stats(q(o64, "bb"), qm(o64, "bb"))
out["bb_f64_v131_vs_v130"] = stats(q(n64, "bb"), q(o64, "bb"))
out["bb_f32_v131_vs_v130"] = stats(q(n32, "bb"), q(o32, "bb"))
out["bb_f32_vs_f64_v131"] = stats(q(n32, "bb"), q(n64, "bb"))
out["relax_v131_vs_mumax3"] = stats(q(n64, "relax"), qm(n64, "relax"))
out["relax_a24ab7f_vs_mumax3"] = stats(q(orl, "relax"), qm(n64, "relax"))  # same mumax3 cache
out["relax_v131_vs_a24ab7f"] = stats(q(n64, "relax"), q(orl, "relax"))
json.dump(out, open(H / "summary_v131.json", "w"), indent=1)
for k, v in out.items(): print(f"{k:28s} class {v['class_match']:2d}/64  |dQ|<0.05 {v['dQ_lt_0.05']:2d}/64  median {v['median_dQ']:.2e}  max {v['max_dQ']:.3g}")
