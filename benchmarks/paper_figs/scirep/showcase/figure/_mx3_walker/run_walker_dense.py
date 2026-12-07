"""Native mumax3 dense J-sweep for the Zhang-Li Walker-breakdown strip,
matched cell-for-cell to Claude-SD's dense GPU sweep
(make_walker_breakdown_matched.py): 200x10x1 cells @ 5 nm, Neel wall
(tanh/sech, core along y) seeded along x, Ms=860e3, Aex=13e-12,
alpha=0.05, xi=0.5, P=0.5, 1 ns per current, same 24-point J grid.
Velocity extracted from the table's <mx>(t) via x_w = L(1-<mx>)/2 (same
method as benchmarks/mx3_runner_walker_check.py). Writes
mumax_walker_dense.json = {"J": v}.
"""
import json, subprocess, tempfile, pathlib
import numpy as np

HERE = pathlib.Path(__file__).parent
MX3EXE = r"D:/Mumax3/mumax3.exe"

Nx, Ny = 200, 10
dx = 5e-9
L = Nx * dx

TEMPLATE = """SetGridSize({nx}, {ny}, 1)
SetCellSize(5e-9, 5e-9, 5e-9)
Msat = 860e3
Aex = 13e-12
alpha = 0.05
Xi = 0.5
Pol = 0.5
m = twodomain(-1,0,0, 0,1,0, 1,0,0)
J = vector({J:.6e}, 0, 0)
tableautosave(2e-14)
run(1e-9)
"""

J_arr = np.concatenate([
    np.array([0.05, 0.1, 0.2, 0.35, 0.6, 1.0]),
    np.arange(1.2, 4.61, 0.2),
]) * 1e12

rows = {}
tmp = pathlib.Path(tempfile.mkdtemp(prefix="mx3walkerdense_", dir=str(HERE)))
for J in J_arr:
    scr = tmp / f"wk_{J:.0e}.mx3"
    scr.write_text(TEMPLATE.format(nx=Nx, ny=Ny, J=J))
    out = tmp / f"wk_{J:.0e}.out"
    subprocess.run([MX3EXE, "-o", str(out), str(scr)], capture_output=True)
    tbl = np.loadtxt(out / "table.txt")
    t, mx_avg = tbl[:, 0], tbl[:, 1]
    sel = t > 0.5e-9
    v = -(L / 2) * np.polyfit(t[sel], mx_avg[sel], 1)[0]
    rows[f"{J:.3e}"] = v
    print(f"J={J/1e12:6.2f}e12  v={v:9.1f} m/s")

out_json = HERE / "mumax_walker_dense.json"
out_json.write_text(json.dumps(rows, indent=1))
print(f"wrote {out_json}")
