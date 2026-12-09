"""Build the SI minimizer table (LaTeX rows) from results_<date>/results.json.

Marks (computed, not hand-placed):
  a  final energy above the lowest energy found for that case by more than
     1e-4 relative (a different, higher state)
  b  solver did not reach its own stop criterion (CS: converged flag false), or
     the common f64 evaluator finds max|m x H| > 1000 A/m
Usage: python make_si_table.py results_20261209
"""
import json, sys, pathlib

d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results_20261209")
R = json.loads((d / "results.json").read_text())
COLS = ["csd_bb_f64", "csd_bb_f32", "mx_minimize", "csd_relax_f64", "csd_relax_f32",
        "mx_relax", "csd_min_f64"]
LABEL = {"strip_Py": r"Py strip (100\,K)", "strip_Co": r"Co strip (387\,K)",
         "sp4_S": r"SP\#4 S-state (10\,K)", "skx_K5_D2": r"skyrmion $(K_5,D_2)$",
         "skx_K3_D4": r"skyrmion $(K_3,D_4)$", "skx_K6_D6": r"skyrmion $(K_6,D_6)$",
         "skx_K2_D6": r"skyrmion $(K_2,D_6)$"}
cases = list(dict.fromkeys(r["case"] for r in R))
report = []
for c in cases:
    rows = {r["solver"]: r for r in R if r["case"] == c}
    Emin = min(r["E_J"] for r in rows.values())
    cells = []
    for s in COLS:
        r = rows[s]
        rel = (r["E_J"] - Emin) / abs(Emin)
        mark = ""
        if rel > 1e-4:
            mark += "a"
        if r.get("all_converged") is False or r["max_torque_Apm"] > 1e3:
            mark += "b"
        t = r["solver_s"]
        txt = f"{t:.2f}" if t < 10 else f"{t:.1f}" if t < 100 else f"{t:.0f}"
        cells.append(txt + (f"$^{{{mark}}}$" if mark else ""))
        report.append(f"{c:10s} {s:14s} t={t:9.3f} steps={r['steps']:7d} dE/|Emin|={rel:9.2e} "
                      f"tq={r['max_torque_Apm']:9.3g} conv={r.get('all_converged')} mark={mark}")
    print(LABEL[c] + " & " + " & ".join(cells) + r" \\")
print()
print("\n".join(report))
