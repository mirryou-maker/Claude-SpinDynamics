"""Tables and figures for F1 from the CSVs in results/ only.

Writes
  results/summary_mc.csv   splitting vs direct MC (z-scores) in the 1e-1..1e-3 range
  results/summary_fp.csv   splitting vs Fokker-Planck down to ~1e-10, efficiency
  results/summary_dt.csv   dt = 1e-13 vs 5e-14 (weighted ensemble)
  fig_wer_fp.png           WER(t) for i = 1.5, 2, 3: FP, WE, Roy-type splitting, direct MC
  fig_efficiency.png       variance reduction per replica-step vs direct MC

Statistics: every estimate is the mean of G i.i.d. groups (independent
ensembles in the same GPU run); sem = sd/sqrt(G); 95 % CI = Student-t.
z vs FP uses sqrt(sem^2 + fp_err^2), fp_err = |Richardson(16k,32k) - W(32k)|.
Efficiency: work-normalised relative variance WNRV = (replica-steps per
group up to t) * G * sem^2 / mean^2 (= replica-steps needed for relative error
1); direct MC: WNRV_MC = (t/dt) (1-p)/p with p = FP. gain = WNRV_MC / WNRV.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
fp = pd.read_csv(RES / "fpref.csv")
LBL = {"weighted_ensemble": "weighted ensemble", "roy_splitting": "Roy-type splitting",
       "direct": "direct MC"}
COL = {"weighted_ensemble": "#0072B2", "roy_splitting": "#D55E00", "direct": "#009E73"}
MK = {"weighted_ensemble": "o", "roy_splitting": "s", "direct": "^"}


def with_fp(df):
    d = df.merge(fp, on=["i", "t_ns"], how="left")
    d["z_fp"] = (d["mean"] - d["wer_fp_extrap"]) / np.sqrt(d["sem"]**2 + d["fp_err"]**2)
    d["ratio_fp"] = d["mean"] / d["wer_fp_extrap"]
    d["rel_sem"] = d["sem"] / d["mean"]
    d["wnrv"] = d["replica_steps_per_group"] * d["G"] * d["sem"]**2 / d["mean"]**2
    p = d["wer_fp_extrap"]
    d["wnrv_mc"] = (d["t_ns"] * 1e-9 / d["dt"]) * (1 - p) / p
    d["gain_vs_mc"] = d["wnrv_mc"] / d["wnrv"]
    d["steps_for_10pct"] = d["wnrv"] / 0.01
    return d


def summary_mc():
    d = with_fp(pd.read_csv(RES / "mc.csv"))
    mc = d[d.method == "direct"].set_index(["i", "t_ns"])
    rows = []
    for m in ("weighted_ensemble", "roy_splitting"):
        x = d[d.method == m].set_index(["i", "t_ns"])
        z = (x["mean"] - mc["mean"]) / np.sqrt(x["sem"]**2 + mc["sem"]**2)
        rows.append(pd.DataFrame(dict(method=m, mc_mean=mc["mean"], mc_sem=mc["sem"],
                                      est=x["mean"], est_sem=x["sem"], z_vs_mc=z,
                                      fp=x["wer_fp_extrap"], z_mc_vs_fp=mc["z_fp"],
                                      occupancy_min=x["occupancy_min"])))
    k0 = RES / "kill0.csv"
    if k0.exists():     # Roy splitting with mz_kill = 0 (threshold mismatch)
        x = with_fp(pd.read_csv(k0)).set_index(["i", "t_ns"])
        z = (x["mean"] - mc["mean"]) / np.sqrt(x["sem"]**2 + mc["sem"]**2)
        rows.append(pd.DataFrame(dict(method="roy_splitting_kill0", mc_mean=mc["mean"],
                                      mc_sem=mc["sem"], est=x["mean"], est_sem=x["sem"],
                                      z_vs_mc=z, fp=x["wer_fp_extrap"], z_mc_vs_fp=mc["z_fp"],
                                      occupancy_min=x["occupancy_min"])))
    s = pd.concat(rows).reset_index()
    s["ratio_vs_mc"] = s["est"] / s["mc_mean"]
    s.to_csv(RES / "summary_mc.csv", index=False, float_format="%.5g")
    return s


def summary_fp():
    d = with_fp(pd.read_csv(RES / "fp.csv"))
    cols = ["method", "i", "t_ns", "mean", "ci_lo", "ci_hi", "rel_sem", "wer_fp_extrap",
            "fp_err", "ratio_fp", "z_fp", "replica_steps_per_group", "wnrv", "wnrv_mc",
            "gain_vs_mc", "steps_for_10pct", "occupancy_mean", "occupancy_min",
            "weight_sum_maxdev"]
    d[cols].to_csv(RES / "summary_fp.csv", index=False, float_format="%.5g")
    return d


def summary_dt():
    p = RES / "dt.csv"
    if not p.exists():
        return None
    d = with_fp(pd.read_csv(p))
    a, b = d[d.dt == 1e-13].set_index("t_ns"), d[d.dt == 5e-14].set_index("t_ns")
    s = pd.DataFrame(dict(wer_dt1e13=a["mean"], sem1=a["sem"], wer_dt5e14=b["mean"],
                          sem2=b["sem"], fp=a["wer_fp_extrap"],
                          z_between=(a["mean"] - b["mean"]) / np.sqrt(a["sem"]**2 + b["sem"]**2),
                          z_fp_dt5e14=b["z_fp"])).reset_index()
    s.to_csv(RES / "summary_dt.csv", index=False, float_format="%.5g")
    return s


def summary_calib():
    """8 independent runs per (method, i): is the per-run Student-t sem right
    (dispersion = sd of run means / mean reported sem ~ 1, chi2 vs FP ~ dof),
    and does the pooled estimate (8 x 256 groups) agree with FP?"""
    p = RES / "calib.csv"
    if not p.exists():
        return None
    parts = [pd.read_csv(p)]
    if (RES / "calibdt.csv").exists():
        parts.append(pd.read_csv(RES / "calibdt.csv"))
    d = with_fp(pd.concat(parts))
    out = []
    for (m, dt, i, t), g in d.groupby(["method", "dt", "i", "t_ns"]):
        k = len(g)
        fpv, fpe = g["wer_fp_extrap"].iloc[0], g["fp_err"].iloc[0]
        pooled = g["mean"].mean()
        psem = g["mean"].std(ddof=1) / np.sqrt(k)        # from the run-to-run spread
        psem_rep = np.sqrt((g["sem"]**2).sum()) / k      # from the reported sems
        chi2 = float((((g["mean"] - fpv) / np.sqrt(g["sem"]**2 + fpe**2))**2).sum())
        out.append(dict(method=m, dt=dt, i=i, t_ns=t, runs=k, fp=fpv, pooled=pooled,
                        pooled_sem=psem, pooled_ratio=pooled / fpv,
                        z_pooled=(pooled - fpv) / np.sqrt(psem**2 + fpe**2),
                        z_pooled_rep=(pooled - fpv) / np.sqrt(psem_rep**2 + fpe**2),
                        dispersion=g["mean"].std(ddof=1) / g["sem"].mean(),
                        chi2=chi2, dof=k, rel_sem_run=float((g["sem"] / g["mean"]).mean()),
                        psem_reported=psem_rep))
    s = pd.DataFrame(out)
    s.to_csv(RES / "summary_calib.csv", index=False, float_format="%.5g")
    return s


def fig_wer(d, dmc):
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9})
    fig, ax = plt.subplots(2, 3, figsize=(7.5, 4.6), sharex="col",
                           gridspec_kw=dict(height_ratios=[2.2, 1]))
    for c, i in enumerate((1.5, 2.0, 3.0)):
        f = fp[fp.i == i].sort_values("t_ns")
        a, r = ax[0, c], ax[1, c]
        a.semilogy(f.t_ns, f.wer_fp_extrap, "k-", lw=1, label="Fokker–Planck")
        r.axhline(1, color="k", lw=0.8)
        for m, dd in (("direct", dmc), ("weighted_ensemble", d), ("roy_splitting", d)):
            x = dd[(dd.method == m) & (dd.i == i)].sort_values("t_ns")
            if x.empty:
                continue
            off = {"direct": 0, "weighted_ensemble": -0.012, "roy_splitting": 0.012}[m]
            yerr = [x["mean"] - x["ci_lo"].clip(lower=1e-300), x["ci_hi"] - x["mean"]]
            a.errorbar(x.t_ns + off, x["mean"], yerr=yerr, fmt=MK[m], ms=3, lw=0.8,
                       color=COL[m], label=LBL[m], capsize=1.5)
            rr = x["mean"] / x["wer_fp_extrap"]
            re = [(x["mean"] - x["ci_lo"]) / x["wer_fp_extrap"],
                  (x["ci_hi"] - x["mean"]) / x["wer_fp_extrap"]]
            r.errorbar(x.t_ns + off, rr, yerr=re, fmt=MK[m], ms=3, lw=0.8, color=COL[m],
                       capsize=1.5)
        a.set_title(f"J = {i:g} J$_{{c0}}$")
        a.set_ylim(1e-11, 1.5)
        r.set_ylim(0.4, 1.6)
        r.set_xlabel("pulse length t (ns)")
        if c == 0:
            a.set_ylabel("WER = P(m$_z$(t) > −0.5)")
            r.set_ylabel("estimate / FP")
            a.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(HERE / "fig_wer_fp.png", dpi=300)
    plt.close(fig)


def fig_eff(d):
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.0))
    for m in ("weighted_ensemble", "roy_splitting"):
        for i, mk in ((1.5, "o"), (2.0, "s"), (3.0, "^")):
            x = d[(d.method == m) & (d.i == i) & (d["mean"] > 0)]
            ax[0].loglog(x.wer_fp_extrap, x.gain_vs_mc, mk, ms=3.5, color=COL[m],
                         mfc="none" if m == "roy_splitting" else COL[m],
                         label=f"{LBL[m]}, J={i:g}J$_{{c0}}$")
            ax[1].loglog(x.wer_fp_extrap, x.steps_for_10pct, mk, ms=3.5, color=COL[m],
                         mfc="none" if m == "roy_splitting" else COL[m])
    for i, ls in ((1.5, ":"), (2.0, "--"), (3.0, "-.")):
        x = d[(d.method == "weighted_ensemble") & (d.i == i)].sort_values("wer_fp_extrap")
        ax[1].loglog(x.wer_fp_extrap, x.wnrv_mc / 0.01, ls, color="#009E73", lw=1,
                     label=f"direct MC (binomial), J={i:g}J$_{{c0}}$")
    ax[0].axhline(1, color="k", lw=0.7)
    ax[0].set_xlabel("WER (FP)"); ax[0].set_ylabel("variance reduction per replica-step")
    ax[1].set_xlabel("WER (FP)"); ax[1].set_ylabel("replica-steps for 10 % rel. error")
    ax[0].legend(fontsize=6, frameon=False)
    ax[1].legend(fontsize=6, frameon=False)
    for a in ax:
        a.invert_xaxis()
    fig.tight_layout()
    fig.savefig(HERE / "fig_efficiency.png", dpi=300)
    plt.close(fig)


def fig_calib(sc):
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    style = {("weighted_ensemble", 1.5, 1e-13): ("o", "#0072B2", "WE, 1.5 J$_{c0}$"),
             ("weighted_ensemble", 1.5, 5e-14): ("o", "#56B4E9", "WE, 1.5 J$_{c0}$, dt/2"),
             ("weighted_ensemble", 2.0, 1e-13): ("s", "#0072B2", "WE, 2 J$_{c0}$"),
             ("weighted_ensemble", 3.0, 1e-13): ("^", "#0072B2", "WE, 3 J$_{c0}$"),
             ("roy_splitting", 2.0, 1e-13): ("s", "#D55E00", "Roy-type, 2 J$_{c0}$")}
    for (m, i, dt), (mk, c, lab) in style.items():
        x = sc[(sc.method == m) & (sc.i == i) & np.isclose(sc.dt, dt, rtol=1e-6, atol=0.0)].sort_values("fp")
        if x.empty:
            continue
        q = 2.365   # t(0.975, 7): 8 runs
        mfc = "none" if dt != 1e-13 else c
        ax.errorbar(x.fp, x.pooled_ratio, yerr=q * x.pooled_sem / x.fp, fmt=mk, ms=3, lw=0.7,
                    color=c, mfc=mfc, capsize=1.5, label=lab)
    ax.axhline(1, color="k", lw=0.7)
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.set_ylim(0.7, 1.3)
    ax.set_xlabel("WER (FP)"); ax.set_ylabel("pooled estimate / FP (8 runs)")
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "fig_calib.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    smc = summary_mc()
    sfp = summary_fp()
    sdt = summary_dt()
    pd.set_option("display.width", 220)
    print(smc.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(sfp[["method", "i", "t_ns", "mean", "rel_sem", "wer_fp_extrap", "ratio_fp", "z_fp",
               "gain_vs_mc", "occupancy_min"]].to_string(index=False,
                                                        float_format=lambda v: f"{v:.4g}"))
    if sdt is not None:
        print(sdt.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    scal = summary_calib()
    if scal is not None:
        print(scal.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        fig_calib(scal)
    fig_wer(sfp, with_fp(pd.read_csv(RES / "mc.csv")))
    fig_eff(sfp)
    print("figures written")
