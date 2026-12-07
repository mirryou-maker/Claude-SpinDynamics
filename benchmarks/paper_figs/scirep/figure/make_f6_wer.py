"""Fig. 6 (revised, F1 draft): replica-batched STT switching statistics and
rare-event write-error rate, plus Supplementary Fig. S11 (F1 efficiency).

Reads ONLY recorded data (no GPU). Inputs are the records of the fdd90d9
build, R = benchmarks/batched_finite_T:
  R/out/stt_fp_compare.json             panel (a)  P_sw(J), FP exact
  R/wer/results/fpref.csv               FP WER reference (Richardson)
  R/wer/results/summary_calib.csv       pooled 8-run estimates
  R/wer/results/summary_mc.csv          direct MC (2^20 trials)
  R/wer/results/summary_fp.csv          single-run gain/occupancy

Writes paper/figure/Fig6_batched_stt_wer.{png,pdf} and
paper/figure/FigS11_wer_efficiency.{png,pdf}. The existing Fig6_batched_stt.*
(single panel, paper/showcase/figure/make_stt_batched.py) is NOT overwritten.

Error bars: pooled estimate of 8 independent runs (8 x 256 i.i.d. groups);
95 % CI = t(0.975, 7) x sd(run means)/sqrt(8), as in
benchmarks/wer_splitting/make_figures.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # repo root (copied to benchmarks/paper_figs/scirep/figure)
sys.path.insert(0, str(HERE))
import npj_style as sty  # noqa: E402

sty.apply()
import matplotlib.pyplot as plt  # noqa: E402

# project figure rule: 8-10 pt text at the printed width, minimum 7 pt
plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 7.5})

# inputs: records of the fdd90d9 build
RC = ROOT / "benchmarks" / "batched_finite_T"
WER = RC / "wer" / "results"
FPJ = RC / "out" / "stt_fp_compare.json"
fpref = pd.read_csv(WER / "fpref.csv")
cal = pd.read_csv(WER / "summary_calib.csv")
mc = pd.read_csv(WER / "summary_mc.csv")
sfp = pd.read_csv(WER / "summary_fp.csv")
Q7 = 2.3646  # t(0.975, 7)

I_STYLE = {1.5: dict(marker="o", color="#0072B2"),
           2.0: dict(marker="s", color="#009E73"),
           3.0: dict(marker="^", color="#CC79A7")}
ROY = "#D55E00"


def pooled(method, i, dt):
    x = cal[(cal.method == method) & np.isclose(cal.i, i) & np.isclose(cal.dt, dt, rtol=1e-6, atol=0)]
    return x.sort_values("t_ns")


def panel_label(ax, s):
    ax.text(-0.22, 1.04, f"({s})", transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")


# ---------------------------------------------------------------- Fig. 6
fig, ax = plt.subplots(1, 3, figsize=(sty.DOUBLE_COL, 2.55),
                       gridspec_kw=dict(width_ratios=[1, 1.08, 1.08]))
fig.subplots_adjust(left=0.075, right=0.99, bottom=0.17, top=0.9, wspace=0.42)

# (a) P_sw(J) at 2 ns versus the exact FP solution (unchanged data of old Fig. 6)
fpd = json.loads(FPJ.read_text())
i_a = np.array(fpd["i"]); P = np.array(fpd["P_sim"]); N = fpd["N"]
a = ax[0]
# Neel-Brown + Sun closed form, identical to paper/showcase/figure/make_stt_batched.py
mu0, g0 = 4e-7 * np.pi, 1.760859630e11
Ms_, K_, al_ = 580e3, 0.5e6, 0.02
Hk = 2 * K_ / (mu0 * Ms_)
f0 = (al_ * g0 * mu0 * Hk / (1 + al_**2)) * np.sqrt(fpd["Delta"] / np.pi) / (2 * np.pi)
jx = np.linspace(0.78, 1.32, 240)
Pth = 1 - np.exp(-2e-9 * f0 * np.exp(-fpd["Delta"] * np.maximum(0.0, 1 - jx)**2))
a.plot(fpd["fp_dense"]["i"], fpd["fp_dense"]["P"], "k-", lw=1.0, label="Fokker–Planck")
a.plot(jx, Pth, "k:", lw=1.0, label="Néel–Brown+Sun")
a.errorbar(i_a, P, yerr=np.sqrt(np.maximum(P * (1 - P), 1e-12) / N), fmt="o", ms=2.8,
           color="#0072B2", capsize=1.5, lw=0.7, label=f"batched ({N}/pt)")
a.set_xlabel(r"$J/J_{c0}$")
a.set_ylabel(r"$P_\mathrm{sw}$ (2 ns)")
a.set_xlim(0.78, 1.32); a.set_ylim(-0.03, 1.05)
a.legend(loc="lower right", bbox_to_anchor=(1.03, -0.02), handlelength=1.1, fontsize=7, labelspacing=0.3)
sty.auto_minor(a)
panel_label(a, "a")

# (b) WER(t) = P(m_z(t) > -0.5): FP lines, pooled weighted-ensemble estimates,
#     direct MC (2^20 trials)
b = ax[1]
for i, st in I_STYLE.items():
    f = fpref[np.isclose(fpref.i, i)].sort_values("t_ns")
    b.semilogy(f.t_ns, f.wer_fp_extrap, "-", color="k", lw=0.8)
    dt = 5e-14 if i == 1.5 else 1e-13
    x = pooled("weighted_ensemble", i, dt)
    b.errorbar(x.t_ns, x.pooled, yerr=Q7 * x.pooled_sem, fmt=st["marker"], ms=3,
               color=st["color"], lw=0.7, capsize=1.2, label=fr"$J={i:g}\,J_{{c0}}$")
    m = mc[(mc.method == "weighted_ensemble") & np.isclose(mc.i, i)]
    b.plot(m.t_ns, m.mc_mean, marker="x", ls="none", ms=3.5, color="0.35", mew=0.8)
b.plot([], [], "k-", lw=0.8, label="Fokker–Planck")
b.plot([], [], marker="x", ls="none", ms=3.5, color="0.35", mew=0.8, label="direct MC")
b.set_xlabel("pulse length $t$ (ns)")
b.set_ylabel(r"WER $=P[m_z(t)>-0.5]$")
b.set_xlim(0, 4.4); b.set_ylim(3e-11, 2)
b.set_yticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1])
b.legend(loc="upper right", handlelength=1.2, borderaxespad=0.3)
panel_label(b, "b")

# (c) pooled estimate / FP versus WER, 95 % CI
c = ax[2]
c.axhline(1, color="k", lw=0.7)
for i, st in I_STYLE.items():
    dt = 5e-14 if i == 1.5 else 1e-13
    x = pooled("weighted_ensemble", i, dt)
    c.errorbar(x.fp, x.pooled_ratio, yerr=Q7 * x.pooled_sem / x.fp, fmt=st["marker"],
               ms=3, color=st["color"], lw=0.7, capsize=1.2,
               label=fr"WE, ${i:g}\,J_{{c0}}$")
x = pooled("roy_splitting", 2.0, 1e-13)
c.errorbar(x.fp * 1.25, x.pooled_ratio, yerr=Q7 * x.pooled_sem / x.fp, fmt="s", ms=3,
           mfc="none", color=ROY, lw=0.7, capsize=1.2, label=r"Roy-type, $2\,J_{c0}$")
c.set_xscale("log")
c.set_xlim(2, 3e-11)          # WER decreasing to the right
c.set_xticks([1, 1e-3, 1e-6, 1e-9])
c.set_ylim(0.3, 1.45)
c.set_xlabel("WER (Fokker–Planck)")
c.set_ylabel("estimate / Fokker–Planck")
c.legend(loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.8,
         borderaxespad=0.3)
panel_label(c, "c")
sty.savefig(fig, "Fig6_batched_stt_wer")
plt.close(fig)

# ---------------------------------------------------------------- Fig. S11
fig, ax = plt.subplots(1, 3, figsize=(sty.DOUBLE_COL, 2.45))
fig.subplots_adjust(left=0.075, right=0.99, bottom=0.18, top=0.9, wspace=0.42)
a = ax[0]
for mth, fill in (("weighted_ensemble", True), ("roy_splitting", False)):
    for i, st in I_STYLE.items():
        x = sfp[(sfp.method == mth) & np.isclose(sfp.i, i)].sort_values("wer_fp_extrap")
        a.loglog(x.wer_fp_extrap, x.gain_vs_mc, st["marker"], ms=3,
                 color=st["color"] if fill else ROY,
                 mfc=st["color"] if fill else "none", mew=0.7)
a.axhline(1, color="k", lw=0.7)
a.set_xlim(2, 3e-11)
a.set_xticks([1, 1e-3, 1e-6, 1e-9])
a.set_xlabel("WER (Fokker–Planck)")
a.set_ylabel("efficiency gain vs direct MC")
for i, st in I_STYLE.items():
    a.plot([], [], st["marker"], color=st["color"], ms=3, label=fr"WE, ${i:g}\,J_{{c0}}$")
a.plot([], [], "s", color=ROY, mfc="none", ms=3, label="Roy-type")
a.legend(loc="upper left", handlelength=1.0)
panel_label(a, "a")

b = ax[1]
for mth, ls in (("weighted_ensemble", "-"), ("roy_splitting", "--")):
    for i, st in I_STYLE.items():
        x = sfp[(sfp.method == mth) & np.isclose(sfp.i, i)].sort_values("t_ns")
        b.plot(x.t_ns, x.occupancy_min, ls, marker=st["marker"], ms=2.5,
               color=st["color"] if mth == "weighted_ensemble" else ROY, lw=0.8,
               mfc=st["color"] if mth == "weighted_ensemble" else "none")
b.set_ylim(0, 1.08)
b.set_xlabel("pulse length $t$ (ns)")
b.set_ylabel("min. slot occupancy up to $t$")
b.plot([], [], "-", color="0.3", lw=0.8, label="weighted ensemble")
b.plot([], [], "--", color=ROY, lw=0.8, label="Roy-type")
b.legend(loc="center right", handlelength=1.6)
panel_label(b, "b")

c = ax[2]
c.axhline(1, color="k", lw=0.7)
for dt, fill, lab in ((1e-13, False, r"$\Delta t=10^{-13}$ s"),
                      (5e-14, True, r"$\Delta t=5\times10^{-14}$ s")):
    x = pooled("weighted_ensemble", 1.5, dt)
    col = "#0072B2" if fill else "#E69F00"
    c.errorbar(x.fp * (1.0 if fill else 1.6), x.pooled_ratio,
               yerr=Q7 * x.pooled_sem / x.fp, fmt="o" if fill else "D", ms=3, color=col,
               mfc=col if fill else "none", lw=0.7, capsize=1.2, label=lab)
c.set_xscale("log")
c.set_xlim(0.5, 1e-10)
c.set_xticks([1e-1, 1e-4, 1e-7, 1e-10])
c.set_ylim(0.94, 1.09)
c.set_xlabel(r"WER (Fokker–Planck), $J=1.5\,J_{c0}$")
c.set_ylabel("pooled WE / Fokker–Planck")
c.legend(loc="upper left", handlelength=1.0)
panel_label(c, "c")
sty.savefig(fig, "FigS11_wer_efficiency")
plt.close(fig)

