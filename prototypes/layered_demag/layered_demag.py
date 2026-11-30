"""
Method A prototype: open-BC demag on a grid that is uniform in-plane (dx, dy)
but has a non-uniform layer thickness t_k along z.

H_k(r) = - sum_l  N^{kl}(r - r') M_l(r')        (cell-averaged over target cell)

N^{kl} is the exact Newell (1993) cell-pair tensor generalised to unequal
source/target boxes.  Per dimension the double integral over a target interval
of length a and a source interval of length b at lower-corner offset X gives
    G(X) - G(X+a) - G(X-b) + G(X+a-b)
which for a == b reduces to Newell's 2G(X) - G(X+a) - G(X-a).  The product over
the three dimensions is exactly the 64-term sum in src/demag.cpp
(nx + ia - id) -> X + ia*a - id*b.  Normalisation: 1 / (4 pi V_target).

In-plane: zero-padded 2D FFT (2nx x 2ny); out-of-plane: dense nz x nz layer-pair
sum in Fourier space.  Pure numpy, double precision; reference implementation
for verification only (not optimised).
"""
from __future__ import annotations

import numpy as np

FOUR_PI = 4.0 * np.pi


# --- Newell antiderivatives (vectorised copies of src/demag.cpp) ------------
def newell_f(x, y, z):
    x = np.abs(x); y = np.abs(y); z = np.abs(z)
    x2, y2, z2 = x * x, y * y, z * z
    r = np.sqrt(x2 + y2 + z2)
    val = np.zeros_like(r)
    d_xz = np.sqrt(x2 + z2)
    d_xy = np.sqrt(x2 + y2)
    with np.errstate(divide="ignore", invalid="ignore"):
        val += np.where(d_xz > 0, y * (z2 - x2) * 0.5 * np.arcsinh(y / d_xz), 0.0)
        val += np.where(d_xy > 0, z * (y2 - x2) * 0.5 * np.arcsinh(z / d_xy), 0.0)
        val -= np.where(x > 0, x * y * z * np.arctan(y * z / (x * r)), 0.0)
    val += (2.0 * x2 - y2 - z2) * r / 6.0
    return np.where(r > 0, val, 0.0)


def newell_g(x, y, z):
    z = np.abs(z)
    x2, y2, z2 = x * x, y * y, z * z
    r = np.sqrt(x2 + y2 + z2)
    val = np.zeros_like(r)
    d_xy = np.sqrt(x2 + y2)
    d_yz = np.sqrt(y2 + z2)
    d_xz = np.sqrt(x2 + z2)
    with np.errstate(divide="ignore", invalid="ignore"):
        val += np.where(d_xy > 0, x * y * z * np.arcsinh(z / d_xy), 0.0)
        val += np.where(d_yz > 0, y * (3 * z2 - y2) / 6.0 * np.arcsinh(x / d_yz), 0.0)
        val += np.where(d_xz > 0, x * (3 * z2 - x2) / 6.0 * np.arcsinh(y / d_xz), 0.0)
        val -= np.where(z > 0, z * z2 / 6.0 * np.arctan(x * y / (z * r)), 0.0)
        val -= np.where(y != 0, z * y2 * 0.5 * np.arctan(x * z / (y * r)), 0.0)
        val -= np.where(x != 0, z * x2 * 0.5 * np.arctan(y * z / (x * r)), 0.0)
    val -= x * y * r / 3.0
    return np.where(r > 0, val, 0.0)


def pair_tensor(X, Y, Z, at, as_, bt, bs, ct, cs):
    """Cell-pair demag tensor between a target box (at,bt,ct) and a source box
    (as_,bs,cs) whose lower corners differ by (X,Y,Z) (target - source).
    X, Y, Z broadcastable arrays.  Returns dict of the 6 components."""
    out = {k: 0.0 for k in ("xx", "yy", "zz", "xy", "xz", "yz")}
    for ia in (0, 1):
        for id_ in (0, 1):
            x = X + ia * at - id_ * as_
            for ib in (0, 1):
                for ie in (0, 1):
                    y = Y + ib * bt - ie * bs
                    for ic in (0, 1):
                        for ig in (0, 1):
                            z = Z + ic * ct - ig * cs
                            s = 1.0 if (ia + id_ + ib + ie + ic + ig) % 2 == 0 else -1.0
                            out["xx"] = out["xx"] + s * newell_f(x, y, z)
                            out["yy"] = out["yy"] + s * newell_f(y, x, z)
                            out["zz"] = out["zz"] + s * newell_f(z, y, x)
                            out["xy"] = out["xy"] + s * newell_g(x, y, z)
                            out["xz"] = out["xz"] + s * newell_g(x, z, y)
                            out["yz"] = out["yz"] + s * newell_g(y, z, x)
    vt = at * bt * ct
    return {k: v / (FOUR_PI * vt) for k, v in out.items()}


class LayeredDemag:
    """Open-BC demag for nx x ny cells in-plane and len(t) layers of thickness t[k]."""

    def __init__(self, nx, ny, dx, dy, t):
        self.nx, self.ny, self.dx, self.dy = nx, ny, dx, dy
        self.t = np.asarray(t, dtype=float)
        self.nz = len(self.t)
        self.zlo = np.concatenate([[0.0], np.cumsum(self.t)[:-1]])
        self.px, self.py = 2 * nx, 2 * ny
        # In-plane offsets in FFT (wrap-around) order; index nx (= -nx) unused -> 0.
        ix = np.fft.fftfreq(self.px, d=1.0 / self.px).astype(int)
        iy = np.fft.fftfreq(self.py, d=1.0 / self.py).astype(int)
        IY, IX = np.meshgrid(iy, ix, indexing="ij")          # (py, px)
        valid = (np.abs(IX) < nx) & (np.abs(IY) < ny)
        X, Y = IX * dx, IY * dy
        nz = self.nz
        self.K = np.zeros((nz, nz, 3, 3, self.py, self.px // 2 + 1), dtype=complex)
        comp = {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2), "xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
        for k in range(nz):
            for l in range(nz):
                Z = self.zlo[k] - self.zlo[l]
                N = pair_tensor(X, Y, Z, dx, dx, dy, dy, self.t[k], self.t[l])
                for name, (a, b) in comp.items():
                    real = np.where(valid, N[name], 0.0)
                    F = np.fft.rfft2(real)
                    self.K[k, l, a, b] = F
                    self.K[k, l, b, a] = F
        self.n_layer_pairs = nz * nz

    def field(self, M):
        """M: (nz, ny, nx, 3) magnetisation [A/m]. Returns H (same shape) [A/m]."""
        nz, ny, nx = self.nz, self.ny, self.nx
        Mf = np.zeros((nz, 3, self.py, self.px // 2 + 1), dtype=complex)
        for l in range(nz):
            for c in range(3):
                Mf[l, c] = np.fft.rfft2(M[l, :, :, c], s=(self.py, self.px))
        # H_k = - sum_l K^{kl} . M_l
        Hf = -np.einsum("klabyx,lbyx->kayx", self.K, Mf)
        H = np.zeros_like(M)
        for k in range(nz):
            for c in range(3):
                H[k, :, :, c] = np.fft.irfft2(Hf[k, c], s=(self.py, self.px))[:ny, :nx]
        return H

    def energy(self, M):
        mu0 = 4e-7 * np.pi
        H = self.field(M)
        dV = self.dx * self.dy * self.t[:, None, None]
        return -0.5 * mu0 * np.sum(dV * np.sum(M * H, axis=-1))
