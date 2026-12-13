"""Decay rate of the ringdown envelope for every run in out/ (see README.md).

Envelope = |Hilbert transform| of <mz>(t) (out-of-plane component, zero at equilibrium);
Gamma from a straight-line fit of ln(envelope) between 10 % and 90 % of the run.
Writes out/summary.json and prints a table.
"""
import glob
import json
import os

import numpy as np
from scipy.signal import hilbert

GAMMA, MU0 = 1.76085963e11, 4e-7 * np.pi
ALPHA, B, MS = 1e-5, 0.1, 140e3
G_KITTEL = ALPHA * GAMMA * (B + MU0 * MS / 2)  # uniform mode of an infinite film, for scale only


def rate(t, mz):
    env = np.abs(hilbert(mz - mz.mean()))
    sel = (t > 0.1 * t[-1]) & (t < 0.9 * t[-1])
    p, cov = np.polyfit(t[sel], np.log(env[sel]), 1, cov=True)
    resid = np.log(env[sel]) - np.polyval(p, t[sel])
    return -p[0], float(np.sqrt(cov[0, 0])), float(resid.std())


rows = {}
for f in sorted(glob.glob("out/csd_*.npz")):
    d = np.load(f)
    rows[os.path.basename(f)[:-4]] = (d["t"], d["m"][:, 2], float(d["wall"]))
for f in sorted(glob.glob("out/mx3_*.out/table.txt") + glob.glob("out/v3111/mx3_*.out/table.txt")):
    a = np.loadtxt(f)
    rows[("v3111_" if "v3111" in f else "") + f.replace(os.sep, "/").split("/")[-2][:-4]] = (a[:, 0], a[:, 3], None)

ref = {}
out = {}
for k, (t, mz, wall) in rows.items():
    g, se, rs = rate(t, mz)
    out[k] = dict(Gamma=g, Gamma_se=se, resid_std=rs, alpha_eff=g / G_KITTEL * ALPHA,
                  amp_end=float(np.abs(hilbert(mz - mz.mean()))[-len(mz) // 20:].mean()), wall=wall)
for k, v in out.items():
    dt = k.split("_")[-1]
    r = out.get(f"csd_cuda_{dt}")
    v["ratio_to_f64"] = v["Gamma"] / r["Gamma"] if r else None
json.dump(dict(G_kittel=G_KITTEL, runs=out), open("out/summary.json", "w"), indent=1)
print(f"Kittel uniform-mode scale: {G_KITTEL:.4e} 1/s")
for k, v in out.items():
    rr = "" if v["ratio_to_f64"] is None else f"{v['ratio_to_f64']:.4f}"
    print(f"{k:28s} Gamma={v['Gamma']:.4e}+-{v['Gamma_se']:.1e}  alpha_eff={v['alpha_eff']:.3e}"
          f"  ratio={rr:7s} resid={v['resid_std']:.1e}")
