"""CS-evaluated max|m x H| (A/m) on the mumax3 Minimize() SP#4 S-states saved by the
DemagAccuracy 6/10/14 check on ubuntu98 (tq/), with the same field set as
run_bench.py setup() for case sp4_S (demag+exchange+Zeeman 0, Ms=8e5, A=1.3e-11)."""
import os, sys, json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, str(ROOT / "build/windows-msvc-cuda/python"))
import micromag as mm
def read_ovf(p):
    with open(p, "rb") as f:
        while b"Begin: Data" not in f.readline(): pass
        np.fromfile(f, "<f4", 1); return np.fromfile(f, "<f4", 3*200*50).reshape(1, 50, 200, 3).astype(float)
g = mm.StructuredGrid(200, 50, 1, 2.5e-9, 2.5e-9, 3e-9)
mat = mm.Material(); mat.Ms = 8e5; mat.A_exchange = 1.3e-11; mat.alpha = 0.5
fs = mm.FieldSumGPU(); ex = mm.ExchangeFieldGPU(g); fs.add(ex)
zee = mm.ZeemanFieldGPU(g, mm.Vec3(0, 0, 0)); fs.add(zee)
demag = mm.DemagFieldGPU(g); probe = mm.RelaxGPU(g)
out = {}
for name, p in [("default(6)_a.out", HERE / "tq/a.out/m_final.ovf"), ("acc6", HERE / "tq/acc6/out/m_final.ovf"),
                ("acc10", HERE / "tq/acc10/out/m_final.ovf"), ("acc14", HERE / "tq/acc14/out/m_final.ovf")]:
    a = read_ovf(p); a /= np.linalg.norm(a, axis=-1, keepdims=True)
    m = mm.VectorField3D(g); mm.from_numpy(m, a); probe.upload(m)
    log = (p.parent / "log.txt").read_text(errors="replace")
    own = [l.split()[-1] for l in log.splitlines() if l.startswith("//MAXTORQUE_T")]
    out[name] = {"cs_max_torque_Apm": float(probe.max_torque_now(mat, demag, fs)),
                 "mumax3_own_maxtorque_T": float(own[-1]) if own else None}
(HERE / "eval_tq.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
