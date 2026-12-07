"""muMAG SP#4 field A on the 200x50x1 mesh (2.5x2.5x3 nm) with mumax+, using the
same protocol as sp4_200x50.mx3 (mumax3) and benchmarks/sp4_trajectory.py (Claude-SD):
m = uniform(1, 0.1, 0) -> relax -> B = (-24.6, 4.3, 0) mT -> 1 ns, sample every 5 ps.
Writes mumaxplus_table.txt (# t mx my mz)."""
import time
from pathlib import Path
import numpy as np
import mumaxplus as mxp

HERE = Path(__file__).resolve().parent
world = mxp.World(cellsize=(2.5e-9, 2.5e-9, 3e-9))
mag = mxp.Ferromagnet(world, mxp.Grid((200, 50, 1)))
mag.msat = 800e3; mag.aex = 13e-12; mag.alpha = 0.02
mag.magnetization = (1, 0.1, 0)
mag.relax()
m0 = mag.magnetization.average()
print("S-state <m> =", np.round(m0, 4))
world.bias_magnetic_field = (-24.6e-3, 4.3e-3, 0.0)
rows = [(0.0, *m0)]
t0 = time.time()
for k in range(200):
    world.timesolver.run(5e-12)
    rows.append(((k + 1) * 5e-12, *mag.magnetization.average()))
a = np.array(rows)
np.savetxt(HERE / "mumaxplus_table.txt", a, header="t mx my mz")
mx = a[:, 1]; k = np.where(np.diff(np.sign(mx)) < 0)[0][0]
tsw = a[k, 0] - mx[k] * (a[k + 1, 0] - a[k, 0]) / (mx[k + 1] - mx[k])
print(f"<mx>(1ns)={mx[-1]:.4f}  t_sw={tsw*1e12:.1f} ps  wall={time.time()-t0:.0f}s")
