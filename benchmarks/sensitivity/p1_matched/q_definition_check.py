# Is the cross-code Q gap the state or the Q estimator? mumax3 Relax() from seed_mx10.ovf at
# D/Dc=0.50 and 1.00, saved; Claude-SD topological_charge_Q evaluated on mumax3's own final m,
# plus Claude-SD RelaxGPU final state from the same seed (both Q estimators reported).
import os, sys, re, subprocess, pathlib, json, math
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, str(HERE.parents[2] / "build/windows-msvc-cuda/python"))
import micromag as mm
Ms, A, K = 800e3, 15e-12, 0.8e6; NX = NY = 100; DX, DZ = 2e-9, 1e-9
DC = 4 * math.sqrt(A * K) / math.pi
g = mm.StructuredGrid(NX, NY, 1, DX, DX, DZ)
def read_ovf(p):
    with open(p, "rb") as f:
        while b"Begin: Data" not in f.readline(): pass
        np.fromfile(f, "<f4", 1); d = np.fromfile(f, "<f4", 3 * NX * NY)
    return d.reshape(1, NY, NX, 3).astype(float)
out = {}
for dd in (0.50, 1.00):
    D = round(dd * DC, 6)
    src = f"""SetGridSize({NX},{NY},1)
SetCellSize({DX:e},{DX:e},{DZ:e})
Msat={Ms:e}
Aex={A:e}
Ku1={K:e}
anisU=vector(0,0,1)
alpha=0.3
Dind={D:e}
m.LoadFile("{(HERE/'seed_mx10.ovf').as_posix()}")
Relax()
print("QRESULT", ext_topologicalcharge.Get())
saveas(m, "final")
"""
    p = HERE / f"_qchk_{dd}.mx3"; p.write_text(src)
    t = subprocess.run([r"D:/Mumax3/mumax3.exe", "-f", "-o", str(HERE / f"_qchk_{dd}.out"), str(p)],
                       capture_output=True, text=True).stdout
    q_mx = float(re.search(r"QRESULT\s+(\S+)", t).group(1))
    a = read_ovf(HERE / f"_qchk_{dd}.out" / "final.ovf"); a /= np.linalg.norm(a, axis=-1, keepdims=True)
    m = mm.VectorField3D(g); mm.from_numpy(m, a)
    out[f"{dd:.2f}"] = {"mumax3_Q_of_mumax3_state": q_mx,
                        "csd_Q_of_mumax3_state": float(mm.topological_charge_Q(m)),
                        "mumax3_state_mean_mz": float(a[..., 2].mean())}
    print(dd, out[f"{dd:.2f}"], flush=True)
(HERE / "q_definition_check.json").write_text(json.dumps(out, indent=1))
