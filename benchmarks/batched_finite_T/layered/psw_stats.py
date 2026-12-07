"""Step 4: P_sw(J) statistics per mesh, R_per replicas per J (binomial errors).
Same physics as test (v): 12x12 nm^2 x 3 nm free layer, T=300 K, demag, STT p=+z, from m=+z.
P_sw(t) = fraction of replicas with thickness-weighted <mz> < 0 at time t."""
import numpy as np, json, time, sys
from common import *

nm = 1e-9
Js = [4e11, 5e11, 6.5e11, 8e11, 1.0e12, 1.2e12, 1.5e12]
tsn = [0.1e-9, 0.2e-9, 0.3e-9]
cases = [  # name, layers, dt, R_per, seed
    ("uniform 3nm x1",       [3*nm],         1e-14,   1024, 11),
    ("uniform 1.5nm x2",     [1.5*nm]*2,     1e-14,   1024, 12),
    ("layered (1,2)",        [1*nm, 2*nm],   1e-14,   1024, 13),
    ("layered (2,1)",        [2*nm, 1*nm],   1e-14,   1024, 14),
    ("uniform 1nm x3",       [1*nm]*3,       1e-14,   1024, 15),
    ("uniform 1nm x3 dt/2",  [1*nm]*3,       5e-15,   512,  16),
    ("layered (1,2) dt/2",   [1*nm, 2*nm],   5e-15,   512,  17),
    ("uniform 0.5nm x6",     [0.5*nm]*6,     2.5e-15, 1024, 18),
]
only = sys.argv[1:]  # optional subset by index
res = {}
try:
    res = json.load(open("psw_results.json"))
except Exception:
    pass
for i, (name, lay, dt, Rp, seed) in enumerate(cases):
    if only and str(i) not in only:
        continue
    if name in res:
        print("exists", name); continue
    t0 = time.time()
    Jr, a, snaps, _ = run_batch(grid(lay), Js, 300.0, Rp, dt, tsn[-1], seed, snapshots=tsn)
    entry = {"layers_nm": [x/nm for x in lay], "dt": dt, "R_per": Rp, "seed": seed,
             "J": Js, "t": tsn, "nsw": []}
    for s in snaps:
        sw = (s[:, 2] < 0).reshape(len(Js), Rp)
        entry["nsw"].append(sw.sum(axis=1).tolist())
    entry["wall_s"] = time.time() - t0
    res[name] = entry
    p = np.array(entry["nsw"][-1]) / Rp
    print(f"{name:22s} P_sw(0.3ns): " + " ".join(f"{x:.3f}" for x in p) + f"  ({entry['wall_s']:.0f}s)",
          flush=True)
    res.setdefault("_provenance", PROV); json.dump(res, open("psw_results.json", "w"), indent=1)
