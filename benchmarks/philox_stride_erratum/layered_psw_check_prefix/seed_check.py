"""Is the test-(v) seed (101 layered / 202 uniform) a low draw? R=1024 per J with the test seeds;
the first 256 replicas reproduce the C++ test exactly (Philox subsequence = r*N + cell)."""
import numpy as np
from common import *
nm = 1e-9
for name, lay, seed in [("layered (1,2) seed101", [1*nm, 2*nm], 101), ("uniform 1.5nm x2 seed202", [1.5*nm]*2, 202)]:
    for J in (5e11, 8e11):
        _, a, _, _ = run_batch(grid(lay), [J], 300.0, 1024, 1e-14, 0.3e-9, seed)
        sw = a[:, 2] < 0
        print(f"{name:26s} J={J:.1e}: first 256 -> {sw[:256].mean():.3f}; replicas 256..1023 -> "
              f"{sw[256:].mean():.3f} (se {np.sqrt(0.25/768):.3f}); all 1024 -> {sw.mean():.3f}", flush=True)
