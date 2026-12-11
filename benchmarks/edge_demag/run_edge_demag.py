"""Cell-by-cell Claude-SD vs mumax3 comparison of a relaxed chiral disk WITH demagnetization.

Same disk as benchmarks/paper_figs/scirep/showcase/figure/_mx3_edge/disk.mx3 (120 nm, 2x2x1 nm
cells, Ms 8e5 A/m, A 15 pJ/m, Ku 0.8 MJ/m^3, D 2 mJ/m^2) but EnableDemag = true.  One .mx3 text is
run by mumax3 and by micromag.mx3 (CPU build path and the GPU builds):
  run : Run(6 ns), alpha = 1      (mumax3; Claude-SD CPU float64)
  min : Minimize()                (mumax3; Claude-SD GPU float64, GPU float32, CPU float64)
Reported: max |dm| over the disk for any component, the same without demag as a control.
  python run_edge_demag.py            # driver
"""
import json, os, pathlib, subprocess, sys, tempfile
import numpy as np
H = pathlib.Path(__file__).resolve().parent; ROOT = H.parents[1]
CUDA = r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64"
BUILD = {"cpu": ROOT / "build/windows-msvc-cuda/python", "gpu_f64": ROOT / "build/windows-msvc-cuda/python",
         "gpu_f32": ROOT / "build/windows-msvc-cuda-f32/python"}
MX3 = os.environ.get("MUMAX3_EXE", "D:/Mumax3/mumax3.exe")
TXT = """SetGridSize(64, 64, 1)
SetCellSize(2e-9, 2e-9, 1e-9)
SetGeom(Circle(120e-9))
Msat = 8e5
Aex = 15e-12
Ku1 = 0.8e6
AnisU = vector(0, 0, 1)
Dind = 2.0e-3
alpha = 1.0
EnableDemag = {demag}
m = Uniform(0, 0, 1)
{cmd}
saveas(m, "final")
"""


def ovf(p, n=64):
    raw = open(p, "rb").read(); tag = b"# Begin: Data Binary "; i = raw.index(tag); b = int(raw[i + len(tag):i + len(tag) + 1])
    o = raw.index(b"\n", i) + 1 + b
    return np.frombuffer(raw, "<f%d" % b, 3 * n * n, o).reshape(n, n, 3).astype(float)


if len(sys.argv) > 1:                                    # worker: kind script outdir
    kind, script, out = sys.argv[1:]
    os.add_dll_directory(CUDA); sys.path.insert(0, str(BUILD[kind])); import micromag as mm
    e = mm.run_mx3(script, outdir=out, gpu=(kind != "cpu"))
    np.save(pathlib.Path(out) / "m.npy", mm.to_numpy(e.m)[0]); print("STEPS", e.minimize_steps, e.minimize_converged)
    sys.exit()

res = {}; keep = {}
for demag in ("false", "true"):
    for name, cmd, kinds in (("run", "Run(6e-9)", ["cpu"]), ("min", "Minimize()", ["cpu", "gpu_f64", "gpu_f32"])):
        d = pathlib.Path(tempfile.mkdtemp(prefix="edge_")); s = d / "disk.mx3"; s.write_text(TXT.format(demag=demag, cmd=cmd))
        (H / f"disk_{name}_demag_{demag}.mx3").write_text(s.read_text())
        p = subprocess.run([MX3, "-http", "", "-f", "-o", str(d / "o"), str(s)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        ref = ovf(next((d / "o").glob("final*.ovf"))); keep[f"mumax3_{name}_{demag}"] = ref
        inside = (ref ** 2).sum(-1) > .5
        for k in kinds:
            o = d / k; o.mkdir(); q = subprocess.run([sys.executable, __file__, k, str(s), str(o)], capture_output=True, text=True, encoding="utf-8", errors="replace")
            if not (o / "m.npy").exists(): print((q.stdout + q.stderr)[-1500:]); continue
            m = np.load(o / "m.npy").astype(float); keep[f"{k}_{name}_{demag}"] = m
            cant = np.hypot(ref[..., 0], ref[..., 1])[inside].max()
            r = {"max_abs_dm": float(np.abs(m - ref)[inside].max()), "max_canting": float(cant), "cells": int(inside.sum()),
                 "same_cells": bool(((m ** 2).sum(-1) > .5).tobytes() == inside.tobytes()), "log": [l for l in (q.stdout + q.stderr).splitlines() if "STEPS" in l or "warn" in l.lower()][-3:]}
            res[f"{name} demag={demag} {k}"] = r; print(name, demag, k, r, flush=True)
(H / "edge_demag.json").write_text(json.dumps(res, indent=1)); np.savez_compressed(H / "edge_states.npz", **keep)
