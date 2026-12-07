"""Regenerate the STT figures from the NEW records with the EXISTING figure
scripts, unchanged except for (i) input paths redirected to this directory's
records and (ii) the output directory redirected to ./figures/ (paper/figure/*
is never written). Scripts used:
  paper/figure/make_f6_wer.py               Fig. 6 (panel a from out/stt_fp_compare.json)
  paper/showcase/figure/make_mtj_mesh.py    Fig. S10 (mtj_mesh_cache_regen.json)
  paper/showcase/figure/make_walker_cmp.py  Supp. Fig. S3 (out/walker/cs_velocities_multifft.json)
  benchmarks/sp5/compare_sp5.py             SP#5 trajectory (out/sp5/core_*.txt)
Run with D:/anaconda3/python.exe (the repo .venv numpy is broken).
"""
import json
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
    tmp = HERE / f"_patched_{tag}.py"
    tmp.write_text(src, encoding="utf-8")
    g = {"__file__": str(script), "__name__": "__main__"}
    cwd = os.getcwd()
    try:
        exec(compile(src, str(tmp), "exec"), g)
    finally:
        os.chdir(cwd)
        tmp.unlink()
    import matplotlib.pyplot as plt
    plt.close("all")


which = sys.argv[1:] or ["f6", "s10", "walker", "sp5"]
P = lambda p: repr(str(p))

if "f6" in which:
    run_patched(ROOT / "paper/figure/make_f6_wer.py",
                [('FPJ = ROOT / "benchmarks" / "stt_fp" / "stt_fp_compare.json"',
                  f"FPJ = Path({P(HERE / 'out' / 'stt_fp_compare.json')})")], "f6")

if "s10" in which:
    run_patched(ROOT / "paper/showcase/figure/make_mtj_mesh.py",
                [('(HERE / "mtj_mesh_cache.json")', f"Path({P(HERE / 'mtj_mesh_cache_regen.json')})")],
                "s10")

if "walker" in which:
    d = json.loads((HERE / "out/walker/cs_velocities_multifft.json").read_text())
    d.pop("_provenance", None)
    tmpj = HERE / "out/walker/_cs_velocities_noprov.json"
    tmpj.write_text(json.dumps(d))
    run_patched(ROOT / "paper/showcase/figure/make_walker_cmp.py",
                [('(HERE / "cs_velocities_multifft.json")', f"pathlib.Path({P(tmpj)})"),
                 ('fig.savefig(HERE / "walker_cs_vs_mx3.png"',
                  f"fig.savefig(pathlib.Path({P(FIG / 'walker_cs_vs_mx3.png')})")], "walker")
    tmpj.unlink()

if "sp5" in which:
    run_patched(ROOT / "benchmarks/sp5/compare_sp5.py",
                [('p = os.path.join(HERE, f)', f"p = os.path.join({P(HERE / 'out' / 'sp5')}, f)"),
                 ('out = os.path.join(HERE, "sp5_core.png")', f"out = {P(FIG / 'sp5_core.png')}")],
                "sp5")
