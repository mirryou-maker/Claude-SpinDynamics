"""Regenerate the figures from the records in this folder (CSV/JSON only),
with the manuscript figure scripts, output redirected to ./figures/ (the
mesh-figure input redirected to mtj_mesh_cache_regen.json here)
(paper/figure/* is never written).
  paper/figure/make_f6_wer.py            Fig. 6 and Fig. S11
      panel a <- out/stt_fp_compare.json, WER <- wer/results/summary_*.csv
  paper/showcase/figure/make_mtj_mesh.py Fig. S10 <- mtj_mesh_cache_regen.json
  layered/analyze.py (run in layered/)   S12 finite-T check figure
Run with D:/anaconda3/python.exe (the repo .venv numpy is broken).
Usage: python make_figures.py [f6] [s10]
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "paper" / "figure"))
import npj_style as sty  # noqa: E402

sty.FIGDIR = FIG                       # savefig() writes FIGDIR/<name>.{pdf,png}


def run_patched(script, repl, tag):
    src = Path(script).read_text(encoding="utf-8")
    for a, b in repl:
        assert a in src, (script, a)
        src = src.replace(a, b)
    g = {"__file__": str(script), "__name__": "__main__"}
    cwd = os.getcwd()
    try:
        exec(compile(src, f"<patched {tag}>", "exec"), g)
    finally:
        os.chdir(cwd)
    import matplotlib.pyplot as plt
    plt.close("all")


which = sys.argv[1:] or ["f6", "s10"]
P = lambda p: repr(str(p))

if "f6" in which:   # the paper script reads this folder's records directly
    run_patched(ROOT / "paper/figure/make_f6_wer.py", [], "f6")

if "s10" in which:
    run_patched(ROOT / "paper/showcase/figure/make_mtj_mesh.py",
                [('(HERE / "mtj_mesh_cache_rngfix.json")', f"Path({P(HERE / 'mtj_mesh_cache_regen.json')})")],
                "s10")
