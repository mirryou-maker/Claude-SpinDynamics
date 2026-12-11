"""LaTeX rows of SI Table S10 from results_v130/<host>/table_s10.json (written by compare_v130.py).

  python make_table_s10.py

Ratios are truncated to three significant figures. A dagger marks a concurrent optimum at the largest
tested K, for which the ratio is an upper bound. Panel (a): float32 batching; panel (b): float64 batching.
"""
import json, math
from pathlib import Path
from compare_v130 import CASES, trunc3
H = Path(__file__).resolve().parent
HOSTS = [("ubuntu94", "RTX 2060 (sm\\_75), 2026-12-09 16:37--19:12 KST"),
         ("ubuntu98", "RTX 3070 Ti (sm\\_86), 2026-12-11 15:52--17:48 KST")]
DAG = "$^\\dagger$"


def sci(x):
    e = math.floor(math.log10(x)); m = round(x / 10**e, 2)
    if m >= 10: m, e = m / 10, e + 1
    return f"${m:.2f}\\times10^{{{e}}}$"


def rat(x, dag=""):
    if x is None: return "--"
    x = trunc3(x); d = max(0, 2 - math.floor(math.log10(x)))
    return f"{x:.{d}f}{dag}"


for p in ("f32", "f64"):
    print(f"% panel {p}")
    for host, head in HOSTS:
        print(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{head}}}}}\\\\")
        d = json.loads((H / "results_v130" / host / "table_s10.json").read_text())
        for c in CASES:
            r = d[c]; q = r["conc_best_prec"]; K = r[f"conc_{q}_mps_K"]
            dag = DAG if K == r[f"conc_{q}_mps_Kmax"] else ""
            kind = {"tiled_g1": f"T, {r['tiled_g1_R']}", "mx3_single": "S", "mx3_conc": f"C, {r['mx3_conc_K']}"}[r["mx3_best_kind"]]
            name = "Macrospin" if c == "macro" else f"${c}\\times{c}$"
            print(" & ".join([name, f"{sci(r['batched_' + p])} ({r['batched_' + p + '_R']})",
                              f"{sci(r['conc_best'])} ({K}, {q}){dag}", rat(r[p + "_over_conc"], dag),
                              f"{sci(r['mx3_best'])} ({kind})", rat(r["batched_" + p] / r["mx3_best"]),
                              rat(r[p + "_over_seq"])]) + " \\\\")
