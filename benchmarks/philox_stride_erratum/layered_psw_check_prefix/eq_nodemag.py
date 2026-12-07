"""Control: same equilibrium observables without demag, K1 = 6e4 J/m^3 (no PMA/shape cancellation).
If the mesh dependence comes from K*m^3 - Kd*m^2 near-cancellation, it should be much weaker here."""
import numpy as np, json, time
from common import *
nm = 1e-9
cases = [("uniform 3nm x1", [3*nm], 1e-14), ("uniform 1.5nm x2", [1.5*nm]*2, 1e-14),
         ("layered (1,2)", [1*nm, 2*nm], 1e-14), ("uniform 1nm x3", [1*nm]*3, 1e-14),
         ("uniform 0.5nm x6", [0.5*nm]*6, 2.5e-15)]
R = 256
ts = 0.1e-9 + np.arange(0, 201) * 2e-12
c = cfg(); c.K1 = 6e4
out = {}
for name, lay, dt in cases:
    t0 = time.time()
    _, _, snaps, _ = run_batch(grid(lay), [0.0], 300.0, R, dt, ts[-1], 7, demag=False, c=c,
                               snapshots=list(ts))
    A = np.array(snaps); up = A[:, :, 2] > 0
    tr = 0.5 * (A[:, :, 0]**2 + A[:, :, 1]**2)
    o = {"mt2": float(tr[up].mean()), "mt2_se": float(tr[up].std() / np.sqrt(R * 20)),
         "norm": float(np.linalg.norm(A, axis=2).mean()), "frac_reversed": float((~up).mean())}
    out[name] = o
    print(f"{name:20s} <m_perp^2>/2={o['mt2']:.4f}+-{o['mt2_se']:.4f} <|m_avg|>={o['norm']:.4f} "
          f"reversed={o['frac_reversed']:.4f} ({time.time()-t0:.0f}s)", flush=True)
json.dump(out, open("eq_nodemag_results.json", "w"), indent=1)
