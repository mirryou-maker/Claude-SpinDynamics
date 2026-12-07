"""mumax3 (float32) on the same steady Neel-wall problem as dw_steady.py.

Two runs per field: mumax3's default solver (adaptive, its recommended setting)
and fixed-dt RK4 (SetSolver(4), dt = DW_DT, matched to the Claude-SD runs).
Usage: py -3.13 benchmarks/precision/dw_steady_mumax3.py <out.json>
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
FIELDS = [float(x) for x in os.environ.get("DW_FIELDS", "1,3,10,30,100,300,1000,3000").split(",")]
DX = float(os.environ.get("DW_DX", "0.5e-9"))
DT = float(os.environ.get("DW_DT", "1e-14"))
T_RUN = float(os.environ.get("DW_T", "1.0e-9"))
T_SET = float(os.environ.get("DW_TSET", "0.5e-9"))
T_RELAX = float(os.environ.get("DW_TRELAX", "1.0e-9"))
DMI = float(os.environ.get("DW_D", "1.5e-3"))
SIGN = float(os.environ.get("DW_NEEL_SIGN", "1"))
LX, LY, LZ = 256e-9, 32e-9, 1e-9
NS = 20

TEMPLATE = """
SetGridSize({nx}, {ny}, 1)
SetCellSize({dx}, {dx}, {lz})
Msat = 1.1e6
Aex = 1.6e-11
Ku1 = 1.25e6
AnisU = vector(0, 0, 1)
Dind = {dmi}
alpha = 0.3
m = TwoDomain(0, 0, 1,  {s}, 0, 0,  0, 0, -1)
{solver}
run({trelax})
print("RELAXED", m.comp(0).average(), m.comp(1).average())
B_ext = vector(0, 0, -{H}*mu0)
run({tset})
t0 := t
for i := 0; i <= {ns}; i++ {{
    print("POS", t - t0, m.comp(2).average() * {half}, m.comp(0).average(), m.comp(1).average())
    if i < {ns} {{
        run({chunk})
    }}
}}
"""


def script(H, adaptive):
    nx, ny = round(LX / DX), round(LY / DX)
    solver = "" if adaptive else f"SetSolver(4)\nFixDt = {DT}"
    return TEMPLATE.format(nx=nx, ny=ny, dx=DX, lz=LZ, dmi=DMI, s=SIGN, solver=solver,
                           H=H, trelax=T_RELAX, tset=T_SET, ns=NS, chunk=T_RUN / NS,
                           half=LX / 2)


def run(H, adaptive):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dw.mx3"
        p.write_text(script(H, adaptive))
        r = subprocess.run([MUMAX, "-cache", str(Path(__file__).resolve().parent / "_mx3_cache"), str(p)],
                           capture_output=True, text=True, timeout=7200)
        txt = r.stdout + r.stderr
        num = r"([-+0-9.eE]+)"
        pts = re.findall(r"POS\s+" + r"\s+".join([num] * 4), txt)
        rel = re.findall(r"RELAXED\s+" + num + r"\s+" + num, txt)
        if r.returncode != 0 or len(pts) < 3:
            raise RuntimeError(txt[-2000:])
        a = np.array(pts, dtype=float)
        t, x = a[:, 0], a[:, 1]
        v = float(np.polyfit(t, x, 1)[0])
        c2 = np.polyfit(t, x, 2)[0]
        disp = x[-1] - x[0]
        qf = float(abs(c2) * t[-1] ** 2 / abs(disp)) if disp != 0 else 0.0
        return {"v": v, "quad_frac": qf, "x_m": x.tolist(), "t_s": t.tolist(),
                "mx_avg": a[:, 2].tolist(), "my_avg": a[:, 3].tolist(),
                "relaxed_mx_my": [float(rel[0][0]), float(rel[0][1])] if rel else None}


def main():
    res = {"precision": "f32", "code": "mumax3", "dx": DX, "dt_fixed": DT, "D": DMI,
           "t_run": T_RUN, "t_settle": T_SET, "t_relax": T_RELAX, "neel_sign": SIGN,
           "runs": []}
    for H in [0.0] + FIELDS:
        row = {"H_Apm": H}
        for adaptive in (True, False):
            row["adaptive" if adaptive else "rk4_fixed"] = run(H, adaptive)
        res["runs"].append(row)
        print(f"mumax3 H={H:7.1f}  v_adapt={row['adaptive']['v']:+.5e} (q={row['adaptive']['quad_frac']:.3f})"
              f"  v_rk4={row['rk4_fixed']['v']:+.5e} (q={row['rk4_fixed']['quad_frac']:.3f})"
              f"  relaxed mx,my={row['adaptive']['relaxed_mx_my']}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
