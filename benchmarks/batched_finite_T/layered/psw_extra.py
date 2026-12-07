"""Extra meshes: 0.75 nm x4 (trend) and 0.5 nm x6 at dt/2 (time-step check). Appends to psw_results.json."""
import numpy as np, json, time
from common import *
nm = 1e-9
Js = [4e11, 5e11, 6.5e11, 8e11, 1.0e12, 1.2e12, 1.5e12]
tsn = [0.1e-9, 0.2e-9, 0.3e-9]
cases = [("uniform 0.75nm x4", [0.75*nm]*4, 5e-15, 512, 19, Js),
         ("uniform 0.5nm x6 dt/2", [0.5*nm]*6, 1.25e-15, 512, 20, [4e11, 8e11, 1.2e12])]
for name, lay, dt, Rp, seed, J in cases:
    if name in json.load(open("psw_results.json")):
        print("exists", name); continue
    t0 = time.time()
    Jr, a, snaps, _ = run_batch(grid(lay), J, 300.0, Rp, dt, tsn[-1], seed, snapshots=tsn)
    e = {"layers_nm": [x/nm for x in lay], "dt": dt, "R_per": Rp, "seed": seed, "J": J, "t": tsn,
         "nsw": [((s[:, 2] < 0).reshape(len(J), Rp)).sum(axis=1).tolist() for s in snaps],
         "wall_s": time.time() - t0}
    res = json.load(open("psw_results.json")); res[name] = e
    res.setdefault("_provenance", PROV); json.dump(res, open("psw_results.json", "w"), indent=1)
    print(f"{name:22s} J={J} P_sw(0.3ns): " + " ".join(f"{x/Rp:.3f}" for x in e["nsw"][-1]) +
          f" ({e['wall_s']:.0f}s)", flush=True)
