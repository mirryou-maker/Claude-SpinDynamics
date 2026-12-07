"""Fokker-Planck write-error-rate (WER) reference for the axially symmetric STT
macrospin, accurate in the far tail (WER down to ~1e-12).

Reuses the model and the Scharfetter-Gummel (SG) finite-volume discretisation of
../stt_fp/fp_axial.py (Brown's 1-D FP in x = m_z with the Slonczewski drift,
zero-flux at x = +-1, delta start at x = +1) and its parameter map
`macrospin_params`. Two changes are needed for the tail and nothing else:

1. The observable is the UNSWITCHED mass  WER(t) = P(m_z(t) > x_thr) = h*sum W[x>x_thr]
   computed directly (1 - P_sw would cancel catastrophically below ~1e-12).
2. Time stepping is second order (BDF2 after `n_be` backward-Euler start-up
   steps, Rannacher-style for the delta initial condition) with a sparse LU
   factorised once. fp_axial's backward Euler at dt = 2e-3 tau_N/Delta is first
   order; in the tail the WER decays like exp(-lambda t) and a first-order rate
   error grows with lambda*t (several % at 1e-9). `convergence()` reports the
   change under N -> 2N and dt -> dt/2.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stt_fp"))
from fp_axial import bern, macrospin_params  # noqa: E402  (reuse model + parameters)


def sg_operator(i, Delta, tau_N, N):
    """dW/dt = A W on N cells of [-1,1] -- identical stencil to fp_axial.psw_fp."""
    h = 2.0 / N
    xf = -1.0 + h * np.arange(N + 1)
    xi = xf[1:-1]
    Df = (1 - xi**2) / (2 * tau_N)
    Pe = 2 * Delta * (xi - i) * h
    cl = Df / h * bern(-Pe)
    cr = Df / h * bern(Pe)
    diag = np.zeros(N)
    diag[1:] += -cr / h
    diag[:-1] += -cl / h
    lo = cl / h          # A[k, k-1]
    up = cr / h          # A[k-1, k]
    A = sp.diags([lo, diag, up], [-1, 0, 1], shape=(N, N), format="csc")
    return A, h


def wer_fp(i, Delta, tau_N, t_out, x_thr=-0.5, N=8000, dt=None, n_be=4):
    """WER(t) = P(m_z(t) > x_thr) from a delta start at m_z = +1, at times t_out (s)."""
    t_out = np.sort(np.asarray(t_out, float))
    A, h = sg_operator(i, Delta, tau_N, N)
    if dt is None:
        dt = 1e-3 * tau_N / Delta
    I = sp.identity(N, format="csc")
    k_thr = int(round((x_thr + 1.0) / h))
    W = np.zeros(N); W[-1] = 1.0 / h
    # Rannacher start: n_be backward-Euler substeps of dt/2 each (smooths the delta)
    lu_be = spla.splu((I - 0.5 * dt * A).tocsc())
    lu_bdf = spla.splu((3 * I - 2 * dt * A).tocsc())
    t = 0.0
    Wprev = None
    res = np.empty(len(t_out)); j = 0
    for _ in range(n_be):
        W = lu_be.solve(W); t += 0.5 * dt
    # one BE step of dt/2 more gives the second BDF2 level spaced by... keep the
    # BDF2 history consistent: take Wprev at t-dt via one extra BE half pair.
    Wprev = W.copy()
    W = lu_be.solve(lu_be.solve(W)); t += dt
    t_end = t_out[-1]
    while j < len(t_out) and t_out[j] <= t + 1e-9 * dt:   # outputs inside start-up
        res[j] = W[k_thr:].sum() * h; j += 1
    while t < t_end - 1e-9 * dt:
        Wn = lu_bdf.solve(4 * W - Wprev)
        Wprev, W = W, Wn
        t += dt
        while j < len(t_out) and t >= t_out[j] - 1e-6 * dt:
            # linear interpolation of log WER between levels (outputs on the grid
            # are exact; off-grid times are interpolated in log space)
            a = (t - t_out[j]) / dt
            s1 = W[k_thr:].sum() * h; s0 = Wprev[k_thr:].sum() * h
            res[j] = np.exp((1 - a) * np.log(max(s1, 1e-300)) + a * np.log(max(s0, 1e-300)))
            j += 1
    return res


def convergence(i, Delta, tau_N, t_out, x_thr=-0.5, N=8000, dt=None):
    """Max relative change of WER(t_out) under N->2N and dt->dt/2."""
    if dt is None:
        dt = 1e-3 * tau_N / Delta
    base = wer_fp(i, Delta, tau_N, t_out, x_thr, N, dt)
    fineN = wer_fp(i, Delta, tau_N, t_out, x_thr, 2 * N, dt)
    finedt = wer_fp(i, Delta, tau_N, t_out, x_thr, N, dt / 2)
    return base, np.abs(fineN / base - 1), np.abs(finedt / base - 1)


if __name__ == "__main__":
    Ms, K, alpha, P, d, V, T = 580e3, 0.5e6, 0.02, 0.5, 10e-9, 1e-24, 300.0
    pp = macrospin_params(Ms, K, alpha, V, T, P, d)
    print(f"Delta={pp['Delta']:.2f} tau_N={pp['tau_N']:.3e}")
    ts = np.arange(0.25, 8.01, 0.25) * 1e-9
    for i in (1.5, 2.0, 3.0):
        b, eN, edt = convergence(i, pp["Delta"], pp["tau_N"], ts)
        print(f"i={i}")
        for t, w, a, c in zip(ts, b, eN, edt):
            print(f"  t={t*1e9:5.2f} ns  WER={w:.3e}  dN={a:.1e}  ddt={c:.1e}")
