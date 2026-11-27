"""mumax3 (float32) on the same slow domain-wall drift problem as dw_slow_drift.py.

Two runs per field: mumax3's default adaptive RK45 (its recommended setting)
and fixed dt = DW_DT RK4 (matched to the Claude-SD runs).
Usage: py -3.13 benchmarks/precision/dw_slow_drift_mumax3.py <out.json>
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

MUMAX = r"D:/Mumax3/mumax3.exe"
out_path = Path(sys.argv[1])
FIELDS = [float(x) for x in os.environ.get("DW_FIELDS", "3,10,30,100,300,1000,3000").split(",")]
DX = float(os.environ.get("DW_DX", "0.5e-9"))
DT = float(os.environ.get("DW_DT", "1e-14"))
T_RUN = float(os.environ.get("DW_T", "0.2e-9"))
LX, LY, LZ = 256e-9, 32e-9, 1e-9
T_RELAX = float(os.environ.get("DW_TRELAX", "1.0e-9"))

TEMPLATE = """
SetGridSize({nx}, {ny}, 1)
SetCellSize({dx}, {dx}, {lz})
Msat = 1.1e6
Aex = 1.6e-11
Ku1 = 1.25e6
AnisU = vector(0, 0, 1)
alpha = 0.3
m = TwoDomain(0, 0, 1,  0, 1, 0,  0, 0, -1)
{solver}
run({trelax})
B_ext = vector(0, 0, -{H}*mu0)
run(0.05e-9)
t0 := t
for i := 0; i <= {ns}; i++ {{
    print("POS", t - t0, m.comp(2).average() * {half})
    if i < {ns} {{
        run({chunk})
    }}
}}
"""

# wall position from <m_z>: x = <m_z> * Lx/2 (sign convention as Claude-SD)
POS_FN = ""


def script(H, adaptive):
    nx, ny = round(LX / DX), round(LY / DX)
    solver = "" if adaptive else f"SetSolver(4)\nFixDt = {DT}"
    ns = 20
    return TEMPLATE.format(nx=nx, ny=ny, dx=DX, lz=LZ, solver=solver, H=H,
                           trelax=T_RELAX, ns=ns, chunk=T_RUN / ns, half=LX / 2)


def run(H, adaptive):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dw.mx3"
        p.write_text(script(H, adaptive))
        r = subprocess.run([MUMAX, "-cache", str(Path(td) / "cache"), str(p)],
                           capture_output=True, text=True, timeout=7200)
        txt = r.stdout + r.stderr
        pts = re.findall(r"POS\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", txt)
        if len(pts) < 3:
            raise RuntimeError(txt[-2000:])
        t = np.array([float(a) for a, _ in pts]); x = np.array([float(b) for _, b in pts])
        return float(np.polyfit(t, x, 1)[0])


def main():
    res = {"precision": "f32", "code": "mumax3", "dx": DX, "dt_fixed": DT, "runs": []}
    for H in [0.0] + FIELDS:
        row = {"H_Apm": H}
        for adaptive in (True, False):
            key = "v_adaptive" if adaptive else "v_rk4_fixed"
            row[key] = run(H, adaptive)
        res["runs"].append(row)
        print(f"mumax3 H={H:8.1f}  v_adapt={row['v_adaptive']:+.5e}  v_rk4={row['v_rk4_fixed']:+.5e}",
              flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
