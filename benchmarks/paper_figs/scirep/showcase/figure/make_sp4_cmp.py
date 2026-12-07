# SP#4 Field A <m_x>(t): Claude-SD (f64 adaptive RK45) vs mumax3 vs MuMax-CO,
# from the archived benchmark trajectories (benchmarks/sp4/*). No new runs.
# No panel titles (info moved to the figure caption); all text +20% vs the
# original showcase draft, for legibility at main-paper reproduction size.
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 18, "axes.labelsize": 18,
                      "xtick.labelsize": 16.2, "ytick.labelsize": 16.2})

HERE = pathlib.Path(__file__).resolve().parent
BM = HERE.parents[4] / "benchmarks" / "sp4"

cs = np.loadtxt(BM / "ours_double_adapt.out" / "m.txt")
cs32 = np.loadtxt(BM / "ours_float32_adapt.out" / "m.txt") \
    if (BM / "ours_float32_adapt.out" / "m.txt").exists() else None
mx = np.loadtxt(BM / "mumax.out" / "table.txt")
co = np.loadtxt(BM / "mumaxCO.out" / "table.txt") \
    if (BM / "mumaxCO.out" / "table.txt").exists() else None

fig, (ax, ax2, ax3) = plt.subplots(1, 3, figsize=(24.05, 6.63),
                                   gridspec_kw={"width_ratios": [1.7, 1.0, 1.15]})
ax.plot(cs[:, 0] * 1e9, cs[:, 1], lw=1.8, color="#1f77b4",
        label="Claude-SD f64 (RK45)")
if cs32 is not None:
    ax.plot(cs32[:, 0] * 1e9, cs32[:, 1], lw=1.2, ls="--", color="#17becf",
            label="Claude-SD f32 (RK45)")
ax.plot(mx[:, 0] * 1e9, mx[:, 1], lw=1.4, ls="-.", color="#d62728",
        label="mumax3")
if co is not None:
    ax.plot(co[:, 0] * 1e9, co[:, 1], lw=1.0, ls=":", color="#9467bd",
            label="MuMax-CO")
import json
_r = json.loads((BM.parent / "sp4_200x50" / "mumag_sp4_field1_submissions.json").read_text())["summary"]["mx_range_all"]
ax.axhspan(_r[0], _r[1], color="0.55", lw=0, alpha=0.5,
           label=r"$\mu$MAG submissions, $\langle m_x\rangle(1\,\mathrm{ns})$")
ax.set_xlabel(r"$t$ (ns)")
ax.set_ylabel(r"$\langle m_x\rangle$")
ax.legend(fontsize=14.4, loc="upper right")
ax.grid(alpha=0.3)
ax.text(-0.09, 1.05, "(a)", transform=ax.transAxes, fontsize=23.4, fontweight="bold")

# zoom on the first switching event
ax2.plot(cs[:, 0] * 1e9, cs[:, 1], lw=1.8, color="#1f77b4")
if cs32 is not None:
    ax2.plot(cs32[:, 0] * 1e9, cs32[:, 1], lw=1.2, ls="--", color="#17becf")
ax2.plot(mx[:, 0] * 1e9, mx[:, 1], lw=1.4, ls="-.", color="#d62728")
if co is not None:
    ax2.plot(co[:, 0] * 1e9, co[:, 1], lw=1.0, ls=":", color="#9467bd")
# t_sw = first zero crossing of <m_x>(t) (linear interpolation), from the data
def t_switch(tr):
    t, m = tr[:, 0], tr[:, 1]
    i = int(np.argmax(m < 0))
    return t[i - 1] + (t[i] - t[i - 1]) * m[i - 1] / (m[i - 1] - m[i])
tsw = {"Claude-SD f64": t_switch(cs), "mumax3": t_switch(mx)}
if cs32 is not None:
    tsw["Claude-SD f32"] = t_switch(cs32)
if co is not None:
    tsw["MuMax-CO"] = t_switch(co)
print("t_sw (ps):", {k: round(v * 1e12, 1) for k, v in tsw.items()})
t_sw_ns = tsw["Claude-SD f64"] * 1e9
ax2.axvline(t_sw_ns, color="gray", ls="--", lw=1.0)
ax2.text(0.05, 0.90, rf"$t_\mathrm{{sw}}\approx {t_sw_ns*1e3:.0f}$ ps", fontsize=14.4,
         transform=ax2.transAxes, va="top")
ax2.set_xlim(0.1, 0.3)
ax2.set_xlabel(r"$t$ (ns)")
ax2.grid(alpha=0.3)
ax2.text(-0.12, 1.05, "(b)", transform=ax2.transAxes, fontsize=23.4, fontweight="bold")

# difference panel: interpolate mumax3 (and MuMax-CO) onto the CS adaptive
# time grid and plot the pointwise difference in <mx>(t)
mx_on_cs = np.interp(cs[:, 0], mx[:, 0], mx[:, 1])
diff_mx = (cs[:, 1] - mx_on_cs) * 100
ax3.plot(cs[:, 0] * 1e9, diff_mx, lw=1.4, color="#d62728", label="Claude-SD $-$ mumax3")
if co is not None:
    co_on_cs = np.interp(cs[:, 0], co[:, 0], co[:, 1])
    diff_co = (cs[:, 1] - co_on_cs) * 100
    ax3.plot(cs[:, 0] * 1e9, diff_co, lw=1.0, ls=":", color="#9467bd",
             label="Claude-SD $-$ MuMax-CO")
ax3.axhline(0, color="0.5", lw=0.8)
ax3.axvline(t_sw_ns, color="gray", ls="--", lw=0.8, alpha=0.6)
print(f"Delta<mx> at t=1ns: {diff_mx[-1]:.2f} pp")
ax3.set_xlabel(r"$t$ (ns)")
ax3.set_ylabel(r"$\Delta\langle m_x\rangle$ (percentage points)")
ax3.legend(fontsize=13.5, loc="lower right")
ax3.grid(alpha=0.3)
ax3.text(-0.15, 1.05, "(c)", transform=ax3.transAxes, fontsize=23.4, fontweight="bold")

fig.tight_layout()
fig.savefig(HERE / "sp4_cmp.png", dpi=200, bbox_inches="tight")
print("wrote sp4_cmp.png")
