"""Analytic macrospin J_c0 and deterministic switching time for the NB32
80x80x1.5 nm CoFeB free layer (item 4 of the regeneration task).

  * Aharoni (1998) demagnetizing factors of the rectangular prism.
  * eps(Lambda) as implemented in BatchedLLGGPU (src/batched_llg_gpu.cu l.141):
        eps = P*Lambda^2 / ((Lambda^2+1) + (Lambda^2-1) m.p)  -> P/2 at Lambda=1.
  * a_J = gamma0*hbar*J*eps/(e*Ms*d) (v1.1.0+), Gilbert-form torque converted to LL.
  * J_c0 = alpha*mu0*Hk_eff*e*Ms*d/(hbar*eps),  mu0*Hk_eff = 2Ku/Ms - mu0*(Nzz-Nxx)*Ms.
  * Deterministic axial dynamics (fp_axial.py docstring):
        dx/dt = alpha*gamma'*mu0*Hk_eff*(1-x^2)(x - i),  i = J/J_c0, gamma'=gamma0/(1+alpha^2)
    t_sw(i) = time from x0 = sqrt(1-0.02^2) (2 % tilt, NB32 protocol) to x = -0.5.
    The NB32 'T=0 threshold' is the smallest J with t_sw <= 3 ns, i.e. i_3ns > 1.

Writes out/jc0/analytic.json and prints the table.
"""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

MU0 = 4e-7 * np.pi
G0 = 1.760859630e11
HBAR = 1.054571817e-34
QE = 1.602176634e-19

Ms, A, Ku, alpha, P, Lam = 1.0e6, 1.5e-11, 1.0e6, 0.02, 0.5, 1.0
Lx, Ly, d = 80e-9, 80e-9, 1.5e-9


def aharoni_Nz(Lx, Ly, Lz):
    a, b, c = Lx / 2, Ly / 2, Lz / 2
    r = np.sqrt(a * a + b * b + c * c)
    ab, bc, ac = np.hypot(a, b), np.hypot(b, c), np.hypot(a, c)
    s = ((b * b - c * c) / (2 * b * c) * np.log((r - a) / (r + a))
         + (a * a - c * c) / (2 * a * c) * np.log((r - b) / (r + b))
         + b / (2 * c) * np.log((ab + a) / (ab - a))
         + a / (2 * c) * np.log((ab + b) / (ab - b))
         + c / (2 * a) * np.log((bc - b) / (bc + b))
         + c / (2 * b) * np.log((ac - a) / (ac + a))
         + 2 * np.arctan(a * b / (c * r))
         + (a ** 3 + b ** 3 - 2 * c ** 3) / (3 * a * b * c)
         + (a * a + b * b - 2 * c * c) / (3 * a * b * c) * r
         + c / (a * b) * (ac + bc)
         - (ab ** 3 + bc ** 3 + ac ** 3) / (3 * a * b * c))
    return s / np.pi


Nzz = aharoni_Nz(Lx, Ly, d)
Nxx = aharoni_Nz(Ly, d, Lx)
Nyy = aharoni_Nz(d, Lx, Ly)
eps = P * Lam ** 2 / ((Lam ** 2 + 1) + (Lam ** 2 - 1) * 1.0)
gp = G0 / (1 + alpha ** 2)


def jc0(dN):
    mu0Hk = 2 * Ku / Ms - MU0 * dN * Ms
    return alpha * mu0Hk * QE * Ms * d / (HBAR * eps), mu0Hk


Jc0_film, mu0Hk_film = jc0(1.0)                 # infinite thin film (Nzz-Nxx = 1)
Jc0_box, mu0Hk_box = jc0(Nzz - Nxx)             # finite 80x80x1.5 nm box
Jc0_nodemag, mu0Hk_nod = jc0(0.0)               # no shape anisotropy at all

x0, xe = np.sqrt(1 - 0.02 ** 2), -0.5


def t_sw(i, mu0Hk):
    w = alpha * gp * mu0Hk
    f = lambda x: 1.0 / ((1 - x * x) * (i - x))
    return quad(f, xe, x0, limit=400)[0] / w


def i_window(tw, mu0Hk):
    return brentq(lambda i: t_sw(i, mu0Hk) - tw, 1.0 + 1e-9, 20.0)


rows = {}
for tw in (1e-9, 2e-9, 3e-9, 10e-9, 30e-9, 100e-9, 200e-9):
    iw = i_window(tw, mu0Hk_box)
    rows[f"{tw*1e9:g}ns"] = dict(i=iw, J=iw * Jc0_box)

out = dict(Nxx=Nxx, Nyy=Nyy, Nzz=Nzz, sumN=Nxx + Nyy + Nzz, eps=eps,
           mu0Hk_eff_box_T=mu0Hk_box, mu0Hk_eff_film_T=mu0Hk_film,
           Jc0_box=Jc0_box, Jc0_film=Jc0_film, Jc0_no_shape=Jc0_nodemag,
           alpha_gammap_mu0Hk=alpha * gp * mu0Hk_box,
           window_threshold=rows,
           t_sw_curve=dict(J=[float(j) for j in np.linspace(1.002, 2.6, 400) * Jc0_box],
                           t=[t_sw(i, mu0Hk_box) for i in np.linspace(1.002, 2.6, 400)]),
           params=dict(Ms=Ms, A=A, Ku=Ku, alpha=alpha, P=P, Lambda=Lam, Lx=Lx, Ly=Ly, d=d,
                       gamma0=G0, tilt=0.02, x_end=xe))
if __name__ == "__main__":
    o = Path(__file__).resolve().parent / "out" / "jc0"
    o.mkdir(parents=True, exist_ok=True)
    (o / "analytic.json").write_text(json.dumps(out, indent=1))
    print(f"Nxx={Nxx:.4f} Nyy={Nyy:.4f} Nzz={Nzz:.4f} (sum {Nxx+Nyy+Nzz:.6f}); eps={eps}")
    print(f"mu0Hk_eff: box {mu0Hk_box:.4f} T, thin film {mu0Hk_film:.4f} T")
    print(f"Jc0: box {Jc0_box/1e12:.4f}e12, film {Jc0_film/1e12:.4f}e12, no shape {Jc0_nodemag/1e12:.4f}e12")
    for k, v in rows.items():
        print(f"  t_w={k:>6}: i={v['i']:.4f}  J={v['J']/1e12:.4f}e12")
