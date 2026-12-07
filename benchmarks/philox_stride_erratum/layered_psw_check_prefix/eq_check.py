"""Thermal equilibrium (J=0, T=300 K) check per mesh: FDT-sensitive observables.
<mx^2+my^2>/2 of the volume-averaged m (uniform mode), <|m_avg|> (shortening by
non-uniform thermal modes), and per-layer <mz>. Sampled 0.1..0.5 ns every 2 ps."""
import numpy as np, json, time
from common import *
nm = 1e-9
cases = [("uniform 3nm x1", [3*nm], 1e-14), ("uniform 1.5nm x2", [1.5*nm]*2, 1e-14),
         ("layered (1,2)", [1*nm, 2*nm], 1e-14), ("layered (2,1)", [2*nm, 1*nm], 1e-14),
         ("uniform 1nm x3", [1*nm]*3, 1e-14), ("uniform 1nm x3 dt/2", [1*nm]*3, 5e-15),
         ("uniform 0.5nm x6", [0.5*nm]*6, 2.5e-15)]
R = 256
ts = 0.1e-9 + np.arange(0, 201) * 2e-12
out = {}
for name, lay, dt in cases:
    t0 = time.time()
    g = grid(lay)
    _, _, snaps, b = run_batch(g, [0.0], 300.0, R, dt, ts[-1], 7, snapshots=list(ts))
    A = np.array(snaps)                       # [nt, R, 3]
    # only count samples while still near +z (exclude thermally reversed replicas)
    up = A[:, :, 2] > 0
    tr = 0.5 * (A[:, :, 0]**2 + A[:, :, 1]**2)
    norm = np.linalg.norm(A, axis=2)
    o = {"mt2": float(tr[up].mean()), "mt2_se": float(tr[up].std() / np.sqrt(R * 20)),
         "norm": float(norm.mean()), "frac_reversed": float((~up).mean()), "wall": time.time()-t0}
    out[name] = o
    print(f"{name:22s} <m_perp^2>/2={o['mt2']:.4f}+-{o['mt2_se']:.4f}  <|m_avg|>={o['norm']:.4f}  "
          f"reversed frac={o['frac_reversed']:.4f} ({o['wall']:.0f}s)", flush=True)
json.dump(out, open("eq_results.json", "w"), indent=1)
