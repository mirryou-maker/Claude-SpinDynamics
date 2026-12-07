"""Functional check (not timed): state after a seeded finite-T batched run.

  CSD_PY=<module dir> python bitcheck.py <out.npz>
  python bitcheck.py --compare a.npz b.npz        # bitwise / max|dm|

Run with the baseline (c303684) double build and the patched double build:
the double build must be bit-identical. Run with the patched f32 build vs the
patched double build: difference = f32 round-off (trajectories of a chaotic
thermal run diverge, so only short runs are compared).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def run(out):
    import fair_common as fc
    mm = fc.import_mm()
    res = {}
    for n, R, steps in [(16, 8, 500), (8, 16, 500), (32, 4, 200)]:
        b = fc.make_batched(mm, R, n, 2.6e11, seed=7)
        b.run(steps)
        res[f"n{n}"] = np.array(b.get_state())
        # T = 0 short run: deterministic, for the f32-vs-f64 comparison
        b0 = fc.make_batched(mm, R, n, 2.6e11, T=0.0, seed=7)
        b0.set_uniform(0.3, 0.2, 0.93)
        b0.run(50)
        res[f"n{n}_T0"] = np.array(b0.get_state())
    np.savez(out, version=mm.__version__, **res)
    print("wrote", out, mm.__version__)


def compare(a, b):
    A, B = np.load(a), np.load(b)
    for k in A.files:
        if k == "version":
            continue
        x, y = A[k], B[k]
        print(f"{k:8s} bitwise_equal={np.array_equal(x, y)}  max|dm|={np.max(np.abs(x - y)):.3e}")


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[1])
