"""Step 2b: T=0 deterministic switching: switching time t_sw(J) from a 0.05 rad tilt, per mesh.
Threshold Jc0 = lowest J switched within 2 ns."""
import numpy as np, math, json, time
from common import *

def tilt_init(theta):
    def f(g, R):
        N = g.size
        st = np.zeros((R, 3, N)); st[:, 0, :] = math.sin(theta); st[:, 2, :] = math.cos(theta)
        return list(st.ravel())
    return f

Js = np.concatenate([np.arange(0.4e11, 3.0e11 + 1, 0.2e10), [4e11, 5e11, 8e11, 1.2e12]])
nm = 1e-9
cases = {
    "uniform 3nm x1":   ([3*nm], 1e-14),
    "uniform 1.5nm x2": ([1.5*nm]*2, 1e-14),
    "layered (1,2)":    ([1*nm, 2*nm], 1e-14),
    "layered (2,1)":    ([2*nm, 1*nm], 1e-14),
    "uniform 1nm x3":   ([1*nm]*3, 1e-14),
    "uniform 0.5nm x6": ([0.5*nm]*6, 2.5e-15),
}
tsn = np.arange(1, 401) * 5e-12   # 5 ps .. 2 ns
out = {"J": Js.tolist()}
for name, (lay, dt) in cases.items():
    t0 = time.time()
    _, a, snaps, _ = run_batch(grid(lay), Js, 0.0, 1, dt, tsn[-1], 1, init=tilt_init(0.05),
                               snapshots=list(tsn))
    mz = np.array([s[:, 2] for s in snaps])          # [nt, R]
    tsw = np.array([tsn[np.argmax(mz[:, r] < 0)] if (mz[:, r] < 0).any() else np.nan
                    for r in range(len(Js))])
    jc = Js[np.argmax(~np.isnan(tsw))] if (~np.isnan(tsw)).any() else np.nan
    out[name] = {"Jc0_2ns": float(jc), "tsw": [None if np.isnan(x) else float(x) for x in tsw]}
    sel = {f"{J:.2g}": (None if np.isnan(x) else round(x*1e12, 1)) for J, x in zip(Js, tsw)
           if J in (1.0e11, 1.5e11, 2e11, 3e11, 5e11, 8e11, 1.2e12)}
    print(f"{name:18s} Jc0(2ns)={jc:.3e}  t_sw[ps]: {sel}  ({time.time()-t0:.0f}s)", flush=True)
json.dump(out, open("jc0_results.json", "w"), indent=1)
