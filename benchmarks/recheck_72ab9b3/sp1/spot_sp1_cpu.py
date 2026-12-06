# Recheck (2026-12-06) of the SP#1 cross-check (Fig. S4 / Fig. 2): re-runs a
# subset of the Claude-SD CPU float64 stage (cs_cpu_job of sp1_crosscheck.py,
# unchanged, same mumax3 seed OVFs) with the current code and compares with
# the stored sp1_crosscheck.json. Writes only into this folder.
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE.parents[2] / "benchmarks/paper_figs/scirep/showcase/figure"
SRC = HERE.parents[2] / "paper/showcase/figure"          # holds the seed OVFs
sys.path.insert(0, str(SRC))
import sp1_crosscheck as sc
JOBS = [(Ms, s, L, seed) for Ms in (800e3,) for s in ("minimize", "relax")
        for L in (100, 110, 120, 130) for seed in ("S", "vortex")]
if __name__ == "__main__":
    old = json.loads((FIG / "sp1_crosscheck.json").read_text())["claude_sd"]
    out = {}
    with ProcessPoolExecutor(6) as ex:
        for t, solver, key, rec in ex.map(sc.cs_cpu_job, JOBS):
            o = old[t][solver]["points"][key]
            d = {"E_new": rec["E_aJ"], "E_old": o["E_aJ"], "dE": rec["E_aJ"] - o["E_aJ"],
                 "branch_new": rec["branch"], "branch_old": o["branch"],
                 "steps_new": rec["steps"], "steps_old": o["steps"]}
            out[f"{t}/{solver}/{key}"] = d
            print(t, solver, key, d, flush=True)
    (HERE / "spot_sp1_cpu.json").write_text(json.dumps(out, indent=1))
