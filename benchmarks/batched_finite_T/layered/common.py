"""Shared setup for the layered-z P_sw discrepancy check (worktree Claude-SD-layered @ c303684).
Same physics as tests/test_layered_batched_gpu.cpp case (v)."""
import os, sys, math
import numpy as np
# 2026-12-02 RNG-fix recompute: build dir from env CSD_PY, source root CSD_SRC;
# provenance (hard commit check) via ../prov.py.  Physics unchanged.
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import prov as P_
mm = P_.import_micromag(os.environ["CSD_PY"])
PROV = P_.prov(mm, os.environ["CSD_SRC"], os.environ["CSD_PY"])

DXY = 3e-9
NXY = 4

def cfg(d_free=3e-9):
    c = mm.BatchedLLGConfig()
    c.Ms = 1.0e6; c.alpha = 0.05; c.A = 1.5e-11; c.K1 = 2.8e5
    c.easy = mm.Vec3(0, 0, 1); c.H_ext = mm.Vec3(0, 0, 0)
    c.d_free = d_free; c.P = 0.6; c.Lambda = 1.0; c.beta = 0.0
    c.p = mm.Vec3(0, 0, 1)
    return c

def grid(layers):
    """layers: list of thicknesses [m]. Equal entries -> classic uniform grid."""
    if len(set(layers)) == 1:
        return mm.StructuredGrid(NXY, NXY, len(layers), DXY, DXY, layers[0])
    return mm.StructuredGrid(NXY, NXY, DXY, DXY, list(layers))

def run_batch(g, Js, T, R_per, dt, t_end, seed, demag=True, init=None, c=None,
              snapshots=None):
    """Returns (J array per replica, avg m [R,3] at t_end, optional snapshot list)."""
    Jr = np.repeat(np.asarray(Js, float), R_per)
    R = len(Jr)
    b = mm.BatchedLLGGPU(R, g, c or cfg(), dt, seed)
    if demag:
        b.enable_demag()
    b.set_J(list(Jr)); b.set_T([float(T)] * R)
    if init is None:
        b.set_uniform(0, 0, 1)
    else:
        b.set_state(init(g, R))
    n = int(round(t_end / dt))
    snaps = []
    if snapshots:
        done = 0
        for ts in snapshots:
            k = int(round(ts / dt)) - done
            b.run(k); done += k
            snaps.append(np.array(b.get_avg_m()).reshape(R, 3))
        b.run(n - done)
    else:
        b.run(n)
    return Jr, np.array(b.get_avg_m()).reshape(R, 3), snaps, b
