"""Rows and derived ratios of main-text Table 2 (ms per field evaluation) from one throughput store.
  python benchmarks/results/table2_from_store.py [store.json]"""
import json, pathlib, sys
H = pathlib.Path(__file__).resolve().parent
d = json.loads(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else H / "all_solvers_v130_20261209.json").read_text())
EV = {"RK4": 4, "RK45-DP": 6}
COL = [("claude-sd", "cuFFT_f32"), ("claude-sd", "VkFFT_f32"), ("mumax3", "f32"), ("mumax-co", "f32"), ("mumax+", "f32")]
T, Q, C = {}, {}, {}
for r in d:
    if r["metric"] != "throughput":
        continue
    s = r["scenario"].split("_")[0]; k = (r["solver"], r["build"]); e = EV[r["integrator"]]
    T.setdefault(s, {})[k] = r["ms_step"] / e; Q.setdefault(s, {})[k] = (r["ms_step_iqr"] or 0) / e; C[s] = r["cells"]
f = lambda x: f"{x:.2f}" if x >= 10 else f"{x:.3f}"
for s in sorted(T, key=C.get):
    t, q = T[s], Q[s]; o = sorted(COL, key=lambda k: t[k]); a, b = o[:2]
    tie = t[b] - t[a] < max(q[a], q[b])
    print(f"{s} {C[s]:8d} & " + " & ".join((r"\textbf{%s}" % f(t[k])) if k == a or (tie and k == b) else f(t[k]) for k in COL) + r" \\")
    cs, mx, co, mp = t[COL[0]], t[COL[2]], t[COL[3]], t[COL[4]]
    print(f"     mx/cs {mx/cs:.3f} cs/mx {cs/mx:.3f} cs/co {cs/co:.3f} mp/cs {mp/cs:.2f} | mx-co diff {abs(mx-co)/min(mx,co)*100:.1f}% maxIQR {max(q[COL[2]]/mx, q[COL[3]]/co)*100:.1f}% tie={tie}"
          f" | f64/f32 {t[('claude-sd','cuFFT_f64')]/cs:.2f} (f64 {t[('claude-sd','cuFFT_f64')]*4:.1f}, f32 {cs*4:.2f}, Vk64 {t[('claude-sd','VkFFT_f64')]*4:.1f} ms/step)")
print("IQR/median > 2%:", sorted([(round(Q[s][k] / T[s][k] * 100, 1), s, *k) for s in T for k in T[s] if Q[s][k] / T[s][k] > .02], reverse=True))
