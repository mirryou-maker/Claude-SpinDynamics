# Fig. 8 (revision 2026-11) — float32 vs float64 on slow, steady domain-wall motion.
# Data: benchmarks/precision/steady_*.json (dw_steady.py, dw_steady_mumax3.py).
# The earlier Bloch-wall protocol (benchmarks/precision/old/) measured a transient
# and is superseded.
# Run: py -3 paper/figure/make_f8_precision.py
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import npj_style as sty  # noqa: E402

sty.apply()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
D = HERE.parents[3] / "benchmarks" / "precision"


def load(name):
    return json.loads((D / name).read_text())


f64 = load("steady_f64.json")
f32 = load("steady_f32.json")
f32c = load("steady_f32comp.json")
mx = load("steady_mumax3.json")
MOB_1D = f64["mob_1d"]                     # gamma0*mu0*Delta/alpha, m/s per A/m


def cs(d):
    H = np.array([r["H_Apm"] for r in d["runs"]])
    v = np.array([r["v_mps"] for r in d["runs"]])
    return H, -v                            # field along -z drives the wall to -x


def mumax(d, key):
    H = np.array([r["H_Apm"] for r in d["runs"]])
    v = np.array([r[key]["v"] for r in d["runs"]])
    return H, -v


H64, v64 = cs(f64)
ref = dict(zip(H64, v64))
curves = [
    ("Claude-SD float64", *cs(f64), "#000000", "o", "-"),
    ("Claude-SD float32", *cs(f32), "#0072B2", "s", "-"),
    ("Claude-SD float32 + compensated update", *cs(f32c), "#009E73", "^", "--"),
    ("mumax3 (float32), default adaptive", *mumax(mx, "adaptive"), "#CC79A7", "D", "--"),
    ("mumax3 (float32), fixed-dt RK4", *mumax(mx, "rk4_fixed"), "#D55E00", "v", "-"),
]

fig, (axa, axb) = plt.subplots(1, 2, figsize=(sty.DOUBLE_COL, sty.DOUBLE_COL * 0.47))
fig.subplots_adjust(left=0.08, right=0.99, top=0.80, bottom=0.14, wspace=0.28)

for lab, H, v, c, mk, ls in curves:
    m = H > 0
    axa.plot(H[m], v[m] / H[m] * 1e3, ls=ls, marker=mk, ms=3.5, lw=1.0, color=c, label=lab)
axa.axhline(MOB_1D * 1e3, color="0.5", lw=0.8, ls=":", label=r"1-D model $\gamma_0\mu_0\Delta/\alpha$")
axa.set_xscale("log")
axa.set_xlabel(r"Driving field $H$ (A m$^{-1}$)")
axa.set_ylabel(r"Wall mobility $v/H$ (mm s$^{-1}$ per A m$^{-1}$)")
axa.set_ylim(0, 1.15 * MOB_1D * 1e3)
fig.legend(*axa.get_legend_handles_labels(), fontsize=7, frameon=False, loc="upper center",
           ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handlelength=2.2)
axa.text(-0.13, 1.03, "(a)", transform=axa.transAxes, fontsize=10, weight="bold")

for lab, H, v, c, mk, ls in curves[1:]:
    m = H > 0
    r = np.array([ref[h] for h in H[m]])
    err = np.maximum(np.abs(v[m] - r) / np.abs(r), 1e-5)
    axb.plot(H[m], err * 100, ls=ls, marker=mk, ms=3.5, lw=1.0, color=c, label=lab)
axb.set_xscale("log"); axb.set_yscale("log")
axb.axhline(1.0, color="0.5", lw=0.6, ls=":")
axb.text(1.1, 1.15, "1 %", fontsize=7, color="0.4")
axb.set_xlabel(r"Driving field $H$ (A m$^{-1}$)")
axb.set_ylabel(r"$|v - v_\mathrm{f64}|/v_\mathrm{f64}$ (%)")
axb.text(-0.15, 1.03, "(b)", transform=axb.transAxes, fontsize=10, weight="bold")

sty.savefig(fig, "Fig4_precision")
print(f"f64 mobility / 1-D model = {np.mean(v64[H64 > 0] / H64[H64 > 0]) / MOB_1D:.4f}")
for lab, H, v, *_ in curves:
    v0 = v[H == 0][0]
    print(f"{lab:42s} v(H=0) = {v0:+.3e} m/s  (= {v0 / (np.mean(v64[H64>0]/H64[H64>0])):+.3f} A/m)")
    for h in (1, 3, 10, 30, 100):
        if h in H:
            vv = v[H == h][0]
            print(f"   H={h:4d}: err {100*(vv-ref[h])/ref[h]:+7.2f} %   drift-corrected {100*(vv-v0-ref[h])/ref[h]:+7.2f} %")
