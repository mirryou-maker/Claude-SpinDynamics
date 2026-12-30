"""Shared setup for the F1 WER splitting benchmarks.

Physics = benchmarks/stt_fp (manuscript Fig. batchstt): Pt/Co-like macrospin,
Ms=580 kA/m, K=0.5 MJ/m^3, alpha=0.02, P=0.5, Lambda=1, d=10 nm, V=(10 nm)^3,
T=300 K, p || easy || z, start at m=+z, unswitched <=> m_z(t) > -0.5.
J = i * Jc0_analytic.

The micromag build is taken from $MICROMAG_BUILD (default: the F1 worktree
CUDA build D:/Claude-Code-R/Claude-SD-f1/build/windows-msvc-cuda/python).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_build = os.environ.get("MICROMAG_BUILD",
                        r"D:\Claude-Code-R\Claude-SD-f1\build\windows-msvc-cuda\python")
if os.name == "nt":
    os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64")
sys.path.insert(0, _build)

import micromag as mm                      # noqa: E402
# provenance + hard commit check (2026-12-02 RNG-fix recompute)
sys.path.insert(0, str(HERE.parent))
import prov as _P                           # noqa: E402
if not str(Path(mm.__file__).resolve()).startswith(str(Path(_build).resolve())):
    raise RuntimeError(f"micromag imported from {mm.__file__}, expected {_build}")
# v1.3.2 recompute: the source tree must be the commit named in
# CSD_REQUIRED_COMMIT (the release carrying the within-bin WE resampling fix).
PROV = _P.prov(mm, os.environ["CSD_SRC"], _build,
               required=os.environ["CSD_REQUIRED_COMMIT"])
from micromag import rare_event            # noqa: E402,F401
sys.path.insert(0, os.path.join(os.environ["CSD_SRC"], "benchmarks", "stt_fp"))
from fp_wer import macrospin_params, wer_fp  # noqa: E402,F401

Ms, K, alpha, P, d, V, T = 580e3, 0.5e6, 0.02, 0.5, 10e-9, 1e-24, 300.0
X_THR = -0.5
PP = macrospin_params(Ms, K, alpha, V, T, P, d)
JC0, DELTA, TAU_N = PP["Jc0"], PP["Delta"], PP["tau_N"]


def config():
    c = mm.BatchedMacrospinConfig()
    c.Ms, c.alpha, c.V, c.K1 = Ms, alpha, V, K
    c.easy = mm.Vec3(0, 0, 1); c.p = mm.Vec3(0, 0, 1)
    c.d_free, c.P, c.Lambda, c.beta = d, P, 1.0, 0.0
    return c


def engine(R, i, seed, dt=1e-13):
    """R replicas, all at J = i*Jc0 (scalar i) or per-slot i (array, length R)."""
    import numpy as np
    b = mm.BatchedMacrospinGPU(int(R), config(), dt, seed=int(seed))
    iv = np.broadcast_to(np.asarray(i, float), (int(R),))
    b.set_J(list(map(float, iv * JC0)))
    b.set_T([T] * int(R))
    return b


def fp_reference(i, t, N=(16000, 32000)):
    """FP WER at times t: value at the finest N and a first-order Richardson
    extrapolation 2*W(2N) - W(N); |extrap - fine| is the FP error bar."""
    import numpy as np
    w1 = wer_fp(i, DELTA, TAU_N, t, X_THR, N=N[0])
    w2 = wer_fp(i, DELTA, TAU_N, t, X_THR, N=N[1])
    ext = 2 * w2 - w1
    return ext, np.abs(ext - w2), w2
