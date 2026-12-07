"""Step 2: deterministic / same-seed equivalence checks."""
import numpy as np, math, time
from common import *

def tilt_init(theta):
    def f(g, R):
        N = g.size
        st = np.zeros((R, 3, N))
        st[:, 0, :] = math.sin(theta); st[:, 2, :] = math.cos(theta)
        return list(st.ravel())
    return f

# (a) equal thicknesses through the LAYERED code path: last layer 1 ulp thicker
t = 1e-9
lay_eq = [t, t, float(np.nextafter(t, 1))]
gu, ge = grid([t, t, t]), grid(lay_eq)
print("is_uniform_z:", gu.is_uniform_z, ge.is_uniform_z)
for T in (0.0, 300.0):
    Js = [8e11]
    for tt in (0.02e-9, 0.1e-9, 0.3e-9):
        _, au, _, bu = run_batch(gu, Js, T, 64, 1e-14, tt, 202, init=tilt_init(0.05))
        _, ae, _, be = run_batch(ge, Js, T, 64, 1e-14, tt, 202, init=tilt_init(0.05))
        su, se = np.array(bu.get_state()), np.array(be.get_state())
        print(f"T={T:5.0f} t={tt*1e9:.2f} ns  max|dm| cell = {np.abs(su-se).max():.2e}  "
              f"Psw uni {np.mean(au[:,2]<0):.3f} lay-eq {np.mean(ae[:,2]<0):.3f}")
