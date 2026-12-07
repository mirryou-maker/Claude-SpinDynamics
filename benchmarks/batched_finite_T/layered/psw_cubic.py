"""Cubic-cell check: 12x12x3 cells of 1 nm (no flat cells, no self-shape anisotropy)."""
import json, time
from common import *
J = [4e11, 8e11, 1.2e12]; Rp = 512; tsn = [0.1e-9, 0.2e-9, 0.3e-9]
for name, g, dt in [("cubic 1nm (12x12x3)", mm.StructuredGrid(12, 12, 3, 1e-9, 1e-9, 1e-9), 1e-14)]:
    if name in json.load(open("psw_results.json")):
        print("exists", name); continue
    t0 = time.time()
    Jr, a, snaps, _ = run_batch(g, J, 300.0, Rp, dt, tsn[-1], 21, snapshots=tsn)
    e = {"layers_nm": [1, 1, 1], "lateral_nm": 1, "dt": dt, "R_per": Rp, "seed": 21, "J": J, "t": tsn,
         "nsw": [((s[:, 2] < 0).reshape(len(J), Rp)).sum(axis=1).tolist() for s in snaps],
         "wall_s": time.time() - t0}
    res = json.load(open("psw_results.json")); res[name] = e
    res.setdefault("_provenance", PROV); json.dump(res, open("psw_results.json", "w"), indent=1)
    print(f"{name} J={J} P_sw(0.3ns): " + " ".join(f"{x/Rp:.3f}" for x in e["nsw"][-1]) +
          f" ({e['wall_s']:.0f}s)", flush=True)
