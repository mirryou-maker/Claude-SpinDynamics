"""SP#4 (Field A) dynamics with the legacy (pure Newell) vs far-field-switched
uniform demag kernel. Same setup as apps/sp4_rk45.cpp / apps/sp4.cpp:
200x50x1 cells of 2.5 x 2.5 x 3 nm, permalloy, initial m tilted 0.5 deg,
B = 25 mT at 170 deg, fixed-step RK4 dt = 0.05 ps for 1 ns (CPU, double).

Usage: python sp4_farfield.py [--t_end 1e-9] [--out sp4_farfield.json]
"""
import argparse
import json
import math
import time

import numpy as np

import micromag as mm


def run(rho, t_end, dt, sample_every):
    mm.set_demag_far_field_rho(rho)
    g = mm.StructuredGrid(200, 50, 1, 2.5e-9, 2.5e-9, 3.0e-9)
    mat = mm.Material.permalloy()
    th = math.radians(170.0)
    B = 25e-3
    mu0 = 4e-7 * math.pi
    H = mm.Vec3(B * math.cos(th) / mu0, B * math.sin(th) / mu0, 0.0)
    heff = mm.EffectiveFieldSum()
    z = mm.ZeemanField(H)
    ex = mm.ExchangeField()
    dm = mm.DemagField(g)
    assert dm.far_field_rho == rho
    heff.add(z); heff.add(ex); heff.add(dm)
    m = mm.VectorField3D(g)
    tilt = math.radians(0.5)
    m.set_uniform(mm.Vec3(math.cos(tilt), math.sin(tilt), 0.0))
    rk = mm.RK4Integrator(dt)
    n = int(round(t_end / dt))
    ts, ms = [], []
    t0 = time.time()
    for k in range(n + 1):
        if k % sample_every == 0:
            a = mm.to_numpy(m).reshape(-1, 3).mean(axis=0)
            ts.append(k * dt); ms.append(a.tolist())
        if k < n:
            rk.step(m, mat, heff)
    mm.set_demag_far_field_rho(8.0)
    return np.array(ts), np.array(ms), time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--t_end", type=float, default=1e-9)
    ap.add_argument("--dt", type=float, default=5e-14)
    ap.add_argument("--out", default="sp4_farfield.json")
    a = ap.parse_args()
    every = 200   # 10 ps
    t_o, m_o, w_o = run(0.0, a.t_end, a.dt, every)
    t_n, m_n, w_n = run(8.0, a.t_end, a.dt, every)
    d = np.abs(m_n - m_o)
    res = dict(t_end=a.t_end, dt=a.dt,
               m_end_old=m_o[-1].tolist(), m_end_new=m_n[-1].tolist(),
               max_dm_over_time=d.max(axis=0).tolist(),
               dm_end=(m_n[-1] - m_o[-1]).tolist(),
               t=t_o.tolist(), m_old=m_o.tolist(), m_new=m_n.tolist())
    print(f"<m>(t_end) legacy : {m_o[-1]}")
    print(f"<m>(t_end) new    : {m_n[-1]}")
    print(f"difference at end : {m_n[-1] - m_o[-1]}")
    print(f"max_t |d<m>|      : {d.max(axis=0)}")
    json.dump(res, open(a.out, "w"), indent=1)
