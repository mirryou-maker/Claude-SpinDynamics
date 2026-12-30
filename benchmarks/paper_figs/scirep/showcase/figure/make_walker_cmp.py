# Composite: Zhang-Li Walker breakdown v(J) - Claude-SD (all 4 GPU builds:
# cuFFT/VkFFT x f32/f64) vs mumax3 sweep. CS velocities from
# cs_velocities_multifft.json (run_walker_multi_fft.py -> _walker_worker.py,
# dense 24-point J grid, EACH build run through the SAME averaging-window
# convention as mumax3: skip the first 50% of the 1 ns window before fitting
# v_DW, matching run_walker_dense.py's `t > 0.5 ns` selection). All builds
# and mumax3 use the SAME Zhang-Li drift-velocity convention (Thiaville's
# 1/(1+xi^2) prefactor), eliminating the ~25% convention gap that existed
# when Claude-SD's default ("bare" Zhang-Li 2004) convention was compared
# directly against mumax3's.
#
# Earlier drafts of this figure used a MISMATCHED averaging window (skip
# only the first 20% for Claude-SD vs. mumax3's 50%), which is why
# Claude-SD's post-breakdown dip looked shallow/smoothed compared to
# mumax3's sharp one: above Walker breakdown the DW motion is oscillatory
# (core precession) rather than a steady drift, so the extracted "average
# velocity" is highly sensitive to exactly which window of that
# non-stationary oscillation is fit -- not a code or physics discrepancy.
# With the window now matched, Claude-SD's dip is close to mumax3's, and
# is consistent across all four GPU build variants (precision/FFT-backend
# choice does not change the qualitative shape).
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12, "axes.labelsize": 12,
                      "xtick.labelsize": 10.8, "ytick.labelsize": 10.8})

HERE = pathlib.Path(__file__).resolve().parent
cs_multi = json.loads((HERE / "cs_velocities_multifft.json").read_text())
mx = json.loads((HERE / "_mx3_walker" / "mumax_walker_dense.json").read_text())

mu_B, e_ch = 9.274e-24, 1.6022e-19
Ms, P, xi, alpha = 860e3, 0.5, 0.5, 0.05

BUILD_STYLE = {
    "cuFFT_f64": dict(color="#0072B2", marker="o", ls="-"),
    "cuFFT_f32": dict(color="#0072B2", marker="o", ls="--"),
    "VkFFT_f64": dict(color="#56B4E9", marker="^", ls="-"),
    "VkFFT_f32": dict(color="#56B4E9", marker="^", ls="--"),
}
BUILD_LABEL = {
    "cuFFT_f64": "Claude-SD cuFFT (f64)", "cuFFT_f32": "Claude-SD cuFFT (f32)",
    "VkFFT_f64": "Claude-SD VkFFT (f64)", "VkFFT_f32": "Claude-SD VkFFT (f32)",
}


def u_of(J):
    return J * P * mu_B / (e_ch * Ms) / (1 + xi**2)   # matched (Thiaville) convention


Jm = np.array(sorted(float(k) for k in mx))
vm = np.array([mx[f"{J:.3e}"] for J in Jm])

# Walker breakdown J_W: the current of maximum steady |v_DW| on the
# reference (cuFFT_f64) sweep, i.e. the end of the steady-drift branch
# (in the 1-D model the steady velocity is largest at breakdown). The
# earlier midpoint-between-asymptotes criterion divided the model lines by
# (1+xi^2) a second time (u_of already contains it) and is not used.
Jc_ref = np.array(sorted(float(k) for k in cs_multi["cuFFT_f64"]))
vc_ref = np.array([cs_multi["cuFFT_f64"][f"{J:.3e}"] for J in Jc_ref])
idx_W = int(np.argmax(np.abs(vc_ref)))
J_W = Jc_ref[idx_W]
J_W_mx = Jm[int(np.argmax(np.abs(vm)))]
print(f"mumax3 velocity maximum at {J_W_mx/1e12:.2f}e12 A/m2")
print(f"Walker breakdown (cuFFT_f64 reference): J_W = {J_W/1e12:.2f}e12 A/m2")

fig, (ax_log, ax_lin) = plt.subplots(1, 2, figsize=(15.0, 6.0))

for name in ["cuFFT_f64", "cuFFT_f32", "VkFFT_f64", "VkFFT_f32"]:
    if name not in cs_multi:
        continue
    Jc = np.array(sorted(float(k) for k in cs_multi[name]))
    vc = np.array([cs_multi[name][f"{J:.3e}"] for J in Jc])
    s = BUILD_STYLE[name]
    ax_log.plot(Jc / 1e12, np.abs(vc), marker=s["marker"], ls=s["ls"], color=s["color"],
                ms=5, lw=1.3, mfc="none" if "f32" in name else s["color"],
                label=BUILD_LABEL[name])
    ax_lin.plot(Jc / 1e12, vc, marker=s["marker"], ls=s["ls"], color=s["color"],
                ms=5, lw=1.3, mfc="none" if "f32" in name else s["color"])

ax_log.plot(Jm / 1e12, np.abs(vm), "s--", ms=6, lw=1.6, color="#D55E00", label="mumax3")
ax_lin.plot(Jm / 1e12, vm, "s--", ms=6, lw=1.6, color="#D55E00")

JJ = np.linspace(0.02e12, 4.7e12, 200)
ax_log.plot(JJ / 1e12, np.abs(-(xi / alpha) * u_of(JJ)), ":", color="gray",
            lw=1.3, label=r"$|v| = (\xi/\alpha)\,u/(1+\xi^2)$ (all)")
ax_log.axvline(J_W / 1e12, color="k", ls="--", lw=1.3, alpha=0.8,
               label=rf"$J_W = {J_W/1e12:.2f}\times10^{{12}}$ A m$^{{-2}}$")
ax_log.set_xscale("log"); ax_log.set_yscale("log")
ax_log.set_xlabel(r"$J$ ($10^{12}$ A m$^{-2}$)")
ax_log.set_ylabel(r"$|v_\mathrm{DW}|$ (m s$^{-1}$)")
ax_log.grid(alpha=0.3, which="both"); ax_log.legend(fontsize=8.5)
ax_log.text(-0.14, 1.05, "(a)", transform=ax_log.transAxes, fontsize=15.6, fontweight="bold")

ax_lin.axvline(J_W / 1e12, color="k", ls="--", lw=1.3, alpha=0.8)
ax_lin.axhline(0, color="0.6", lw=0.8)
ax_lin.set_xlabel(r"$J$ ($10^{12}$ A m$^{-2}$)")
ax_lin.set_ylabel(r"$v_\mathrm{DW}$ (m s$^{-1}$, signed)")
ax_lin.grid(alpha=0.3)
ax_lin.text(-0.14, 1.05, "(b)", transform=ax_lin.transAxes, fontsize=15.6, fontweight="bold")

fig.tight_layout()
fig.savefig(HERE / "walker_cs_vs_mx3.png", dpi=200, bbox_inches="tight")
print("wrote walker_cs_vs_mx3.png")
