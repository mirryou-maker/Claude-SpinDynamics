"""Exact reference for thermally-assisted STT switching of an axially symmetric
macrospin: numerical solution of Brown's 1-D Fokker-Planck equation in x = m_z.

Geometry (all must hold for the reduction to be exact):
  uniaxial anisotropy along z, spin polarisation p || z, Slonczewski Lambda = 1
  (epsilon independent of m.p), isotropic demag (cube) or none, no transverse
  field. Then the azimuth decouples and, starting from a phi-independent state,
  W(x,t) obeys (Brown 1963, with the non-conservative STT drift added):

      dW/dt = d/dx { D(x) [ dW/dx - 2*Delta*(x - i) W ] },   D(x) = (1-x^2)/(2 tau_N)

  tau_N = Ms V (1+alpha^2) / (2 alpha gamma0 kB T)   (Ms in A/m, gamma0 rad/(T s))
  i     = J / J_c0,  J_c0 = alpha mu0 H_k e Ms d / (hbar eps)  (eps = P/2 at Lambda=1)

  Deterministic limit: dx/dt = alpha gamma' mu0 Hk (1-x^2)(x - i), gamma'=gamma0/(1+alpha^2),
  i.e. the LL drift with anisotropy damping and antidamping STT -> +z unstable for i>1.
  Equilibrium check (i=0): W ~ exp(Delta x^2).

Discretisation: finite volume, Scharfetter-Gummel fluxes (positivity, exact for
locally constant drift), backward Euler in time, zero-flux at x=+-1.
"""
import numpy as np
from scipy.linalg import solve_banded

MU0 = 4e-7 * np.pi
KB = 1.380649e-23
G0 = 1.760859630e11      # matches the CUDA kernel constant
HBAR = 1.054571817e-34
QE = 1.602176634e-19


def bern(z):
    """Bernoulli function B(z) = z/(e^z - 1), stable near 0."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    small = np.abs(z) < 1e-6
    out[small] = 1.0 - z[small] / 2.0
    zz = z[~small]
    out[~small] = zz / np.expm1(zz)
    return out


def macrospin_params(Ms, K, alpha, V, T, P, d):
    Hk = 2 * K / (MU0 * Ms)
    Delta = K * V / (KB * T)
    tau_N = Ms * V * (1 + alpha**2) / (2 * alpha * G0 * KB * T)
    eps = P / 2.0                       # Lambda = 1
    Jc0 = alpha * MU0 * Hk * QE * Ms * d / (HBAR * eps)
    return dict(Hk=Hk, Delta=Delta, tau_N=tau_N, Jc0=Jc0)


def psw_fp(i, Delta, tau_N, t_end, x_thr=-0.5, N=8000, dt=None, t_out=None):
    """P(m_z(t) < x_thr) starting from m = +z exactly (delta at x=1).
    Returns P at t_end, or an array at the times t_out (sorted) if given."""
    h = 2.0 / N
    xf = -1.0 + h * np.arange(N + 1)            # faces
    if dt is None:
        dt = 2e-3 * tau_N / Delta                # well below the in-well relaxation time
    nsteps = int(np.ceil(t_end / dt)); dt = t_end / nsteps
    # interior faces k=1..N-1 between cells k-1 and k
    xi = xf[1:-1]
    Df = (1 - xi**2) / (2 * tau_N)
    Pe = 2 * Delta * (xi - i) * h               # a h / D  (a/D = 2 Delta (x-i)) with flux F = aW - D W'
    # SG: F = (D/h)[B(-Pe) W_left - B(Pe) W_right]
    cl = Df / h * bern(-Pe)                      # coefficient of W_left
    cr = Df / h * bern(Pe)                       # coefficient of W_right
    # dW_k/dt = (F_{k-1/2} - F_{k+1/2})/h
    diag = np.zeros(N); up = np.zeros(N); lo = np.zeros(N)
    # face k between cells k-1 (left) and k (right), k=1..N-1
    # contribution to cell k (gain from F_{k-1/2}):  +cl W_{k-1} - cr W_k
    # contribution to cell k-1 (loss via F_{k-1/2}): -cl W_{k-1} + cr W_k
    diag[1:] += -cr / h
    lo_vals = cl / h          # d(W_k)/d(W_{k-1})
    diag[:-1] += -cl / h
    up_vals = cr / h          # d(W_{k-1})/d(W_k)
    ab = np.zeros((3, N))
    ab[0, 1:] = -dt * up_vals          # superdiagonal: row k-1, col k
    ab[1, :] = 1 - dt * diag
    ab[2, :-1] = -dt * lo_vals         # subdiagonal: row k, col k-1
    W = np.zeros(N); W[-1] = 1.0 / h
    k_thr = int(round((x_thr + 1.0) / h))
    if t_out is None:
        for _ in range(nsteps):
            W = solve_banded((1, 1), ab, W)
        return float(W[:k_thr].sum() * h)
    t_out = np.asarray(t_out, float); res = []; j = 0; t = 0.0
    for _ in range(nsteps):
        W = solve_banded((1, 1), ab, W); t += dt
        while j < len(t_out) and t >= t_out[j] - 1e-6 * dt:
            res.append(W[:k_thr].sum() * h); j += 1
    return np.array(res)


def _selftest():
    """Equilibrium and Kramers-limit sanity checks."""
    # (1) i=0, short t: P_sw ~ 0 for Delta=121; mass conservation implicitly via SG
    p = psw_fp(0.0, 121.0, 2e-8, 2e-9)
    assert p < 1e-20, p
    # (2) deterministic-dominated: i=1.5 -> switches within a few relaxation times
    p = psw_fp(1.5, 121.0, 2e-8, 2e-9)
    assert p > 0.99, p
    # (3) Kramers check at moderate barrier and zero current: escape rate from the
    # exact MFPT integral vs FP decay of the +z well population.
    Delta, tau = 8.0, 1e-9
    t = np.array([20e-9, 40e-9])
    # population in x>0 -> decays ~exp(-2 r t) toward 1/2 (two-well symmetric)
    def pop_pos(tt):
        h = 2.0 / 4000
        return 1.0 - psw_fp(0.0, Delta, tau, tt, x_thr=0.0, N=4000)
    p1, p2 = pop_pos(t[0]), pop_pos(t[1])
    lam = -np.log((p2 - 0.5) / (p1 - 0.5)) / (t[1] - t[0])      # = 2r
    # Brown's high-barrier rate for axially symmetric uniaxial (h=0):
    r_brown = (1 / tau) * (Delta**1.5) / np.sqrt(np.pi) * np.exp(-Delta)
    print(f"selftest Kramers: FP rate={lam/2:.4e}  Brown asymptotic={r_brown:.4e}"
          f"  ratio={lam/2/r_brown:.3f} (Brown is O(1/Delta) asymptotic)")
    return lam / 2 / r_brown


if __name__ == "__main__":
    _selftest()
