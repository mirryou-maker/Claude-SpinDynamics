"""Periodic-GPU demag audit, part 1: kernel-level characterisation.

Pure-numpy replica of the two Newell g(x,y,z) helpers:
  * g_cpu  -- DemagFieldPeriodic::newell_g (src/demag_periodic.cpp, v1.1.0):
              atan terms guarded by |y|>0, |x|>0  (correct, odd in x and y)
  * g_bug  -- static ng() in src/demag_periodic_gpu.cu (v1.1.0, before c303684):
              same terms guarded by y>0, x>0      -> drops them for x<0 / y<0
and the identical periodic image-sum (minimum image, +-n_rep images, k=0 not
touched here since we compare real-space kernels).

Output: per geometry, max|N_ab^bug - N_ab^cpu| for the six components,
normalised by max|N_diag| (so 1e-2 means a 1 % of the largest diagonal
element), plus whether the correct off-diagonal is identically zero.

Usage:  python kernel_replica.py   (writes kernel_replica.log next to it)
"""
import numpy as np
from pathlib import Path
import itertools, sys

PI = np.pi


def f_newell(x, y, z):
    x = np.abs(x); y = np.abs(y); z = np.abs(z)
    x2, y2, z2 = x * x, y * y, z * z
    r = np.sqrt(x2 + y2 + z2)
    with np.errstate(divide="ignore", invalid="ignore"):
        dxz = np.sqrt(x2 + z2); dxy = np.sqrt(x2 + y2)
        v = np.where(dxz > 0, y * (z2 - x2) * 0.5 * np.arcsinh(np.where(dxz > 0, y / np.where(dxz > 0, dxz, 1), 0)), 0.0)
        v = v + np.where(dxy > 0, z * (y2 - x2) * 0.5 * np.arcsinh(np.where(dxy > 0, z / np.where(dxy > 0, dxy, 1), 0)), 0.0)
        v = v - np.where(x > 0, x * y * z * np.arctan(y * z / np.where(x > 0, x * r, 1)), 0.0)
        v = v + (2 * x2 - y2 - z2) * r / 6.0
    return np.where(r == 0, 0.0, v)


def g_newell(x, y, z, buggy):
    z = np.abs(z)
    x2, y2, z2 = x * x, y * y, z * z
    r = np.sqrt(x2 + y2 + z2)
    rs = np.where(r > 0, r, 1.0)
    dxy = np.sqrt(x2 + y2); dyz = np.sqrt(y2 + z2); dxz = np.sqrt(x2 + z2)
    v = np.where(dxy > 0, x * y * z * np.arcsinh(z / np.where(dxy > 0, dxy, 1)), 0.0)
    v = v + np.where(dyz > 0, y * (3 * z2 - y2) / 6 * np.arcsinh(x / np.where(dyz > 0, dyz, 1)), 0.0)
    v = v + np.where(dxz > 0, x * (3 * z2 - x2) / 6 * np.arcsinh(y / np.where(dxz > 0, dxz, 1)), 0.0)
    v = v - np.where(z > 0, z * z2 / 6 * np.arctan(x * y / np.where(z > 0, z * rs, 1)), 0.0)
    cy = (y > 0) if buggy else (np.abs(y) > 0)
    cx = (x > 0) if buggy else (np.abs(x) > 0)
    v = v - np.where(cy, z * y2 * 0.5 * np.arctan(x * z / np.where(y != 0, y * rs, 1)), 0.0)
    v = v - np.where(cx, z * x2 * 0.5 * np.arctan(y * z / np.where(x != 0, x * rs, 1)), 0.0)
    v = v - x * y * r / 3.0
    return np.where(r == 0, 0.0, v)


def newell_sum(fun, I, J, K, d1, d2, d3):
    """64-term Newell sum at integer offsets (I,J,K) with cell (d1,d2,d3)."""
    s = 0.0
    for a, b, c, d, e, g in itertools.product((0, 1), repeat=6):
        sg = 1 if (a + b + c + d + e + g) % 2 == 0 else -1
        s = s + sg * fun((I + a - d) * d1, (J + b - e) * d2, (K + c - g) * d3)
    return s / (4 * PI * d1 * d2 * d3)


def periodic_kernel(nx, ny, nz, dx, dy, dz, n_rep=2, buggy=False):
    """Six real-space periodic kernels, arrays (nz, ny, nx)."""
    kz, ky, kx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    I0 = np.where(kx <= nx // 2, kx, kx - nx)
    J0 = np.where(ky <= ny // 2, ky, ky - ny)
    K0 = np.where(kz <= nz // 2, kz, kz - nz)
    gfun = lambda x, y, z: g_newell(x, y, z, buggy)
    out = {c: np.zeros(I0.shape) for c in ("xx", "yy", "zz", "xy", "xz", "yz")}
    for n1 in range(-n_rep, n_rep + 1):
        for n2 in range(-n_rep, n_rep + 1):
            for n3 in range(-n_rep, n_rep + 1):
                I = I0 + n1 * nx; J = J0 + n2 * ny; K = K0 + n3 * nz
                # Same argument permutations as the C++ code (integer offsets)
                out["xx"] += newell_sum(f_newell, I, J, K, dx, dy, dz)
                out["yy"] += newell_sum(f_newell, J, I, K, dy, dx, dz)
                out["zz"] += newell_sum(f_newell, K, J, I, dz, dy, dx)
                out["xy"] += newell_sum(gfun, I, J, K, dx, dy, dz)
                out["xz"] += newell_sum(gfun, I, K, J, dx, dz, dy)
                out["yz"] += newell_sum(gfun, J, K, I, dy, dz, dx)
    return out


GEOMS = [
    # name, nx, ny, nz, dx, dy, dz
    ("film 32x32x1 cubic 5nm",      32, 32, 1, 5e-9, 5e-9, 5e-9),
    ("film 32x32x1 flat 4x4x1nm",   32, 32, 1, 4e-9, 4e-9, 1e-9),
    ("film 32x32x2 cubic",          32, 32, 2, 5e-9, 5e-9, 5e-9),
    ("3D 16x16x8 cubic",            16, 16, 8, 5e-9, 5e-9, 5e-9),
    ("3D 16x12x6 non-cubic",        16, 12, 6, 5e-9, 3e-9, 2e-9),
    ("NB18 small 32x32x4 cubic",    32, 32, 4, 5e-9, 5e-9, 5e-9),
    ("chain 128x1x1 (NB19)",       128, 1, 1, 5e-9, 5e-9, 5e-9),
    ("chain 64x1x1 non-cubic",      64, 1, 1, 5e-9, 3e-9, 2e-9),
    ("2D 32x32x1 x-y only... ",     32, 32, 1, 5e-9, 5e-9, 3e-9),
    ("test 8x8x4",                   8, 8, 4, 5e-9, 5e-9, 5e-9),
    ("test 16x12x2",                16, 12, 2, 5e-9, 5e-9, 5e-9),
]


def main():
    out = Path(__file__).with_name("kernel_replica.log")
    lines = []
    def P(s=""):
        print(s); lines.append(s)
    P("Kernel-level error of the v1.1.0 GPU periodic Newell helper (buggy ng) vs the CPU helper")
    P("err_ab = max|N_ab^GPU-v1.1.0 - N_ab^CPU| / max|N_diag^CPU| ; off-diag 'true0' = correct component is identically 0 (<1e-14)")
    P("odd-parity check: true N_xy is odd in x-offset and in y-offset; buggy kernel breaks it")
    P("")
    hdr = f"{'geometry':32s} " + " ".join(f"{c:>9s}" for c in ("xx", "yy", "zz", "xy", "xz", "yz")) + "   true0(xy,xz,yz)   max|N_off,cpu|/maxdiag"
    P(hdr)
    for name, nx, ny, nz, dx, dy, dz in GEOMS:
        kc = periodic_kernel(nx, ny, nz, dx, dy, dz, buggy=False)
        kb = periodic_kernel(nx, ny, nz, dx, dy, dz, buggy=True)
        dmax = max(np.abs(kc[c]).max() for c in ("xx", "yy", "zz"))
        errs = [np.abs(kb[c] - kc[c]).max() / dmax for c in ("xx", "yy", "zz", "xy", "xz", "yz")]
        true0 = [np.abs(kc[c]).max() < 1e-14 * dmax for c in ("xy", "xz", "yz")]
        offmag = max(np.abs(kc[c]).max() for c in ("xy", "xz", "yz")) / dmax
        P(f"{name:32s} " + " ".join(f"{e:9.2e}" for e in errs)
          + f"   {str(true0):20s}  {offmag:8.2e}")
        np.savez_compressed(Path(__file__).with_name(f"kernel_{nx}x{ny}x{nz}_{dx*1e9:g}x{dy*1e9:g}x{dz*1e9:g}.npz"),
                            **{f"cpu_{c}": kc[c] for c in kc}, **{f"bug_{c}": kb[c] for c in kb})
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
