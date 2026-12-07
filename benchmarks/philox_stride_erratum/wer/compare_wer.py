"""Manuscript WER numbers (main Results/Methods, SI S11) from a results dir.

Usage: python compare_wer.py <old_results_dir> <new_results_dir> <out_csv>
Both dirs must contain the summary_*.csv written by make_figures.py (and
fp.csv for the group-weight check). Every quantity is computed the same way
from old and new so the table is like-for-like.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GAIN_ROWS = {  # (i, t_ns) rows of SI Table "wereff" (identified by FP WER in the old run)
    "WER~0.1-0.5": [(1.5, 1.0), (2.0, 0.5), (3.0, 0.375)],
    "WER~2e-3": [(1.5, 1.75), (2.0, 1.0), (3.0, 0.5)],
    "WER~3e-6": [(1.5, 2.75), (2.0, 1.5)],
    "WER~1.5e-9": [(1.5, 4.0), (2.0, 2.125), (3.0, 1.125)],
}


def rng_(x, fmt="{:.3f}"):
    return (fmt + " -- " + fmt).format(np.min(x), np.max(x))


def numbers(d):
    d = Path(d)
    mc = pd.read_csv(d / "summary_mc.csv")
    cal = pd.read_csv(d / "summary_calib.csv")
    fp = pd.read_csv(d / "summary_fp.csv")
    dtc = pd.read_csv(d / "summary_dt.csv")
    out = {}
    for m, lab in (("weighted_ensemble", "WE"), ("roy_splitting", "fixed(kill -0.5)"),
                   ("roy_splitting_kill0", "fixed(kill 0)")):
        x = mc[mc.method == m]
        if len(x) == 0 and m == "roy_splitting_kill0":
            x = mc[mc.method.str.contains("kill0")]
        if len(x):
            out[f"S11a {lab}: estimate/MC"] = rng_(x.ratio_vs_mc)
            out[f"S11a {lab}: max|z| vs MC"] = f"{np.max(np.abs(x.z_vs_mc)):.2f}"
            if "kill 0" in lab:
                out[f"S11a {lab}: min z vs MC"] = f"{np.min(x.z_vs_mc):.1f}"
                out[f"S11 text: kill0 lowers estimate by (%)"] = rng_(100 * (1 - x.ratio_vs_mc), "{:.0f}")
    xm = mc.drop_duplicates(["i", "t_ns"])
    out["S11a: direct MC vs FP max|z|"] = f"{np.max(np.abs(xm.z_mc_vs_fp)):.2f}"
    cases = [("WE i=1.5 dt=5e-14", "weighted_ensemble", 1.5, 5e-14),
             ("WE i=1.5 dt=1e-13", "weighted_ensemble", 1.5, 1e-13),
             ("WE i=2", "weighted_ensemble", 2.0, 1e-13),
             ("WE i=3", "weighted_ensemble", 3.0, 1e-13),
             ("fixed i=2", "roy_splitting", 2.0, 1e-13)]
    for lab, m, i, dt in cases:
        x = cal[(cal.method == m) & (np.isclose(cal.i, i)) & (np.isclose(cal.dt, dt, rtol=1e-6, atol=0))]
        out[f"S11b {lab}: pooled/FP"] = rng_(x.pooled_ratio)
        out[f"S11b {lab}: max|z|"] = f"{np.max(np.abs(x.z_pooled)):.2f}"
        out[f"S11b {lab}: dispersion"] = rng_(x.dispersion, "{:.2f}")
        out[f"S11b {lab}: WER range (FP)"] = f"{x.fp.max():.2g} -- {x.fp.min():.2g}"
    we = cal[cal.method == "weighted_ensemble"]
    out["S11 text: WE dispersion (all cases)"] = rng_(we.dispersion, "{:.2f}")
    out["S11 text: chi2 of 8 runs vs FP (WE rows, 8 dof)"] = rng_(we.chi2, "{:.1f}")
    fig = we[~((np.isclose(we.i, 1.5)) & (np.isclose(we.dt, 1e-13, rtol=1e-6, atol=0)))]
    out["main: max |pooled/FP-1| over Fig.6 WE cases (%)"] = f"{100 * np.max(np.abs(fig.pooled_ratio - 1)):.1f}"
    out["main: lowest FP WER in Fig.6 WE cases"] = f"{fig.fp.min():.2g}"
    x = we[np.isclose(we.i, 1.5) & np.isclose(we.dt, 1e-13, rtol=1e-6, atol=0)]
    t3 = x[x.t_ns >= 3.0]
    out["SI: i=1.5 dt=1e-13 excess for t>=3 ns (%)"] = rng_(100 * (t3.pooled_ratio - 1), "{:.1f}")
    out["SI: i=1.5 dt=1e-13 max|z| for t>=3 ns"] = f"{np.max(np.abs(t3.z_pooled)):.2f}"
    b7 = x[x.fp < 1e-7]
    out["Methods: i=1.5 dt=1e-13 excess below 1e-7 (%)"] = rng_(100 * (b7.pooled_ratio - 1), "{:.1f}")
    for i in (2.0, 3.0):
        y = we[np.isclose(we.i, i)]
        tail = y[y.fp < 1e-6]
        out[f"S11 ref: i={i:g} pooled tail (<1e-6) min ratio"] = f"{tail.pooled_ratio.min():.3f}"
        out[f"S11 ref: i={i:g} pooled tail max|z|"] = f"{np.max(np.abs(tail.z_pooled)):.2f}"
    out["S11 dt: i=2 dt 1e-13 vs 5e-14 max|z|"] = f"{np.max(np.abs(dtc.z_between)):.2f}"
    w = fp[fp.method == "weighted_ensemble"]; r = fp[fp.method == "roy_splitting"]
    for lab, rows in GAIN_ROWS.items():
        g_we, g_r, wer = [], [], []
        for i, t in rows:
            a = w[np.isclose(w.i, i) & np.isclose(w.t_ns, t)]
            b = r[np.isclose(r.i, i) & np.isclose(r.t_ns, t)]
            g_we.append(f"{a.gain_vs_mc.iloc[0]:.2g}"); g_r.append(f"{b.gain_vs_mc.iloc[0]:.2g}")
            wer.append(f"{a.wer_fp_extrap.iloc[0]:.2g}")
        out[f"Table wereff {lab}: FP WER"] = " / ".join(wer)
        out[f"Table wereff {lab}: WE gain"] = " / ".join(g_we)
        out[f"Table wereff {lab}: fixed gain"] = " / ".join(g_r)
    out["Table wereff: min occupancy fixed i=1.5/2/3"] = " / ".join(
        f"{r[np.isclose(r.i, i)].occupancy_min.min():.3f}" for i in (1.5, 2.0, 3.0))
    out["Table wereff: min occupancy WE"] = " / ".join(
        f"{w[np.isclose(w.i, i)].occupancy_min.min():.3f}" for i in (1.5, 2.0, 3.0))
    out["S11 text: max group-weight deviation"] = f"{fp.weight_sum_maxdev.max():.1e}"
    e = w[np.isclose(w.i, 2.0) & np.isclose(w.t_ns, 2.125)].iloc[0]
    out["S11 eff example i=2 t=2.125: rel SE"] = f"{100 * e.rel_sem:.1f}%"
    out["S11 eff example: steps for 10% (WE)"] = f"{e.steps_for_10pct:.2g}"
    out["S11 eff example: steps for 10% (direct)"] = f"{100 * e.wnrv_mc:.2g}"
    out["S11 eff example: FP WER"] = f"{e.wer_fp_extrap:.2g}"
    out["S11 eff example: replica-steps per group"] = f"{e.replica_steps_per_group:.2g}"
    return out


if __name__ == "__main__":
    o, n = numbers(sys.argv[1]), numbers(sys.argv[2])
    rows = [dict(quantity=k, old=o.get(k, ""), new=n.get(k, "")) for k in o]
    pd.DataFrame(rows).to_csv(sys.argv[3], index=False)
    for r in rows:
        flag = "" if r["old"] == r["new"] else "   *"
        print(f"{r['quantity']:<62} {r['old']:>22} {r['new']:>22}{flag}")
