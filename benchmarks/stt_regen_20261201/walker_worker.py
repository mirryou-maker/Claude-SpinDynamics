"""Worker: dense Zhang-Li Walker-breakdown v(J) sweep for ONE Claude-SD
build (run as a subprocess so multiple GPU builds -- cuFFT/VkFFT x f32/f64
-- can be swept in the same session without import collisions). Uses the
SAME averaging-window convention as the mumax3 reference (run_walker_dense.py):
skip the first 50% of the 1 ns window before fitting v_DW, not the first
20% used in the original NB29-derived script -- the mismatch between those
two conventions, not a code or physics discrepancy, is what previously made
Claude-SD's post-breakdown dip look different from mumax3's (see caption).

Usage: python walker_worker.py <build_python_dir> <src_root>
(regeneration 2026-12-01: physics identical to paper/showcase/figure/_walker_worker.py;
 prints a PROV json line first)
Prints "RESULT J v" lines to stdout.
"""
import os, sys, json
from pathlib import Path
build_dir, src_root = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prov as P_
mm = P_.import_micromag(build_dir)
print("PROV " + json.dumps(P_.prov(mm, src_root, build_dir)), flush=True)
import numpy as np

mu0 = 4e-7 * np.pi
mu_B = 9.274e-24
e_ch = 1.6022e-19
Ms = 860e3; A = 13e-12
alpha = 0.05; xi = 0.5; P = 0.5

mat = mm.Material()
mat.Ms = Ms; mat.A_exchange = A; mat.K_uniaxial = 0.0
mat.easy_axis = mm.Vec3(1, 0, 0); mat.alpha = alpha

l_ex = np.sqrt(2 * A / (mu0 * Ms**2))
dw_pi = np.pi * l_ex

Nx, Ny, Nz = 200, 10, 1
dx = 5e-9
g = mm.StructuredGrid(Nx, Ny, Nz, dx, dx, dx)
x0 = Nx // 2 * dx

a0 = np.zeros((Nz, Ny, Nx, 3))
for ix in range(Nx):
    s = ((ix + 0.5) * dx - x0) / dw_pi
    a0[:, :, ix, 0] = -np.tanh(s)
    a0[:, :, ix, 1] = 1.0 / np.cosh(s)
norms = np.linalg.norm(a0, axis=-1, keepdims=True).clip(1e-20)
a0 = a0 / norms
m0 = mm.VectorField3D(g)
mm.from_numpy(m0, a0)

demag_g = mm.DemagFieldGPU(g)
exch_g = mm.ExchangeFieldGPU(g)
fields_g = mm.FieldSumGPU()
fields_g.add(exch_g)


def dw_pos(m_field):
    a = mm.to_numpy(m_field)[0, :, :, 0]
    mxp = a.mean(axis=0)
    w = np.maximum(1.0 - mxp**2, 0)
    xs = (np.arange(Nx) + 0.5) * dx
    return float(np.sum(xs * w) / w.sum()) if w.sum() > 1e-30 else x0


def make_zl(J_val):
    zl = mm.ZhangLiSTTGPU(g, mm.Vec3(J_val, 0, 0), P, xi)
    zl.thiaville_u = True
    return zl


J_arr = np.concatenate([
    np.array([0.05, 0.1, 0.2, 0.35, 0.6, 1.0]),
    np.arange(1.2, 4.61, 0.2),
]) * 1e12
dt_sw = 2e-14; t_sw = 1.0e-9; n_sw = int(t_sw / dt_sw); chk = 1000

for J_val in J_arr:
    zl = make_zl(J_val)
    torq = mm.SpinTorqueSumGPU(); torq.add(zl)
    integ = mm.RK4IntegratorGPU(g, dt_sw)
    integ.upload(m0)
    pos_list, t_list = [], []
    for step in range(0, n_sw, chk):
        for _ in range(chk):
            integ.step(mat, demag_g, fields_g, torq)
        m_tmp = mm.VectorField3D(g)
        integ.download(m_tmp)
        pos_list.append(dw_pos(m_tmp))
        t_list.append((step + chk) * dt_sw)
    skip = len(t_list) // 2   # matched to mumax3's t > 0.5 ns convention
    p = np.polyfit(t_list[skip:], pos_list[skip:], 1)
    v_dw = float(p[0])
    print(f"RESULT {J_val:.6e} {v_dw:.6f}", flush=True)
