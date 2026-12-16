"""Figure: (a) free-layer loops, (b) stray-field line cut, for L, C, F (results/bench, rep1).

usage: py -3.13 make_figure.py   -> results/layered_stack_example.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "results", "bench")
STY = {"F": dict(color="k", lw=2.2, label="F: uniform dz = 0.2 nm (26 layers)"),
       "L": dict(color="#0072B2", lw=1.2, ls="--", label="L: layered 1.2/1.0/3.0 nm (3 layers)"),
       "C": dict(color="#D55E00", lw=1.2, ls=":", label="C: uniform dz = 1 nm, 1/1/3 nm (5 layers)")}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 9})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for k in ("F", "L", "C"):
    d = np.genfromtxt(os.path.join(B, f"loop_{k}_rep1.csv"), delimiter=",", names=True, dtype=None,
                      encoding=None)
    for br in ("down", "up"):
        s = d[d["branch"] == br]
        o = np.argsort(s["H_mT"])
        H, mz = s["H_mT"][o], s["mz_free"][o]
        kw = dict(STY[k])
        if br == "up":
            kw.pop("label")
        ax[0].plot(H, mz, drawstyle="steps-mid", **kw)
    sm = np.load(os.path.join(B, f"{k}_rep1_stray_map_P.npy"))[..., 2]
    n = sm.shape[0]
    x = (np.arange(n) + 0.5) * 2.0 - n
    row = 0.5 * (sm[n // 2 - 1] + sm[n // 2])
    ax[1].plot(x, row, marker="o", ms=2.5, **{kk: vv for kk, vv in STY[k].items() if kk != "label"})
ax[0].set_xlabel(r"$\mu_0 H$ (mT)")
ax[0].set_ylabel(r"free layer $\langle m_z\rangle$")
ax[0].legend(fontsize=7, loc="center left", frameon=False)
ax[0].set_title("(a) free-layer loop", fontsize=9)
ax[1].set_xlabel("x (nm), line through the pillar centre")
ax[1].set_ylabel(r"stray $\mu_0 H_z$ on free layer (mT)")
ax[1].set_title("(b) reference-layer stray field, P state", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "results", "layered_stack_example.png"), dpi=300)
print("saved")
