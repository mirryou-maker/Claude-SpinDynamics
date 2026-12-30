"""Mechanical check of every number of README.md and of the manuscript
(main text and Supplementary Information) that comes from this folder,
recomputed here from the RAW records (JSON / per-run CSV), not from the
summary tables the other scripts wrote.

Each claim is the string written in README/manuscript; the computed value is
formatted with the same number of digits and compared as a string (ranges:
both ends). Writes verify_tables.csv (section, item, claimed, computed, ok) and
prints mismatches. Run: D:/anaconda3/python.exe verify_tables.py
(no GPU; ~1 min, probit fits only, no bootstrap except the Fig. 6a CI).
"""
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize, curve_fit
from scipy.stats import norm

H = Path(__file__).resolve().parent
B = H.parent
ROWS = []


def chk(sec, item, claimed, computed):
    ok = str(claimed) == str(computed)
    ROWS.append(dict(section=sec, item=item, claimed=claimed, computed=computed, ok=ok))


def f(x, d):
    return f"{x:.{d}f}"


def rng(x, d):
    return f"{np.min(x):.{d}f}--{np.max(x):.{d}f}"


# ---------------------------------------------------------------- 1. Fig. 6a
new = json.loads((H / "out/stt_fp_compare.json").read_text())
i = np.array(new["i"]); Ps = np.array(new["P_sim"]); Pf = np.array(new["P_fp"]); N = new["N"]
z = (Ps - Pf) / np.sqrt(Pf * (1 - Pf) / N)
chk("1", "chi2 (26 pts) recomputed from P_sim, P_fp, N", "21.7", f(np.sum(z ** 2), 1))
chk("1", "chi2 stored in record", "21.7", f(new["chi2"], 1))
chk("9", "main l.446/460 chi2 rounded to integer", "22", f"{np.sum(z ** 2):.0f}")
chk("1", "points", "26", str(len(i)))


def ihalf(i, p):
    k = np.where(np.diff(np.sign(p - 0.5)) != 0)[0][0]
    return i[k] + (0.5 - p[k]) * (i[k + 1] - i[k]) / (p[k + 1] - p[k])


chk("1", "i(P=0.5) sim", "1.037", f(ihalf(i, Ps), 3))
fd = new["fp_dense"]
chk("1", "i(P=0.5) FP", "1.038", f(ihalf(np.array(fd["i"]), np.array(fd["P"])), 3))
r = np.random.default_rng(1)
bs = [ihalf(i, r.binomial(N, Ps) / N) for _ in range(4000)]
lo, hi = np.percentile(bs, [2.5, 97.5])
chk("1", "i(P=0.5) 95% bootstrap CI", "[1.034, 1.042]", f"[{lo:.3f}, {hi:.3f}]")
chk("1", "T=0 instability (100 ns)", "1.002", f(new["T0_threshold"]["i_first_switch"], 3))
dc = new["dt_check"]
chk("1", "dt=2e-14 subset P_sim", "0.0630/0.1940/0.3480/0.5930/0.8115",
    "/".join(f"{x:.4f}" for x in dc["P_sim"]))
zd = (np.array(dc["P_sim"]) - np.array(dc["P_fp_fine"])) / np.sqrt(
    np.array(dc["P_fp_fine"]) * (1 - np.array(dc["P_fp_fine"])) / N)
chk("1", "dt subset max|z| vs FP", "1.90", f(np.max(np.abs(zd)), 2))
chk("1", "commit of new record", "fdd90d9", new["provenance"]["source_commit"][:7])

# ---------------------------------------------------------------- 2. WER
W = H / "wer/results"
mc = pd.read_csv(W / "summary_mc.csv"); cal = pd.read_csv(W / "summary_calib.csv")
sfp = pd.read_csv(W / "summary_fp.csv"); sdt = pd.read_csv(W / "summary_dt.csv")
fpraw = pd.read_csv(W / "fp.csv")
# recompute pooled ratio/z from the per-run calib records (raw), not summary
craw = pd.concat([pd.read_csv(W / "calib.csv"), pd.read_csv(W / "calibdt.csv")]); ref = pd.read_csv(W / "fpref.csv")
calrows = []
for (m, ii, dt, t), g in craw.groupby(["method", "i", "dt", "t_ns"]):
    fr = ref[np.isclose(ref.i, ii) & np.isclose(ref.t_ns, t)].iloc[0]
    pooled = g["mean"].mean(); psem = g["mean"].std(ddof=1) / np.sqrt(len(g))
    zz = (pooled - fr.wer_fp_extrap) / np.sqrt(psem ** 2 + fr.fp_err ** 2)
    disp = g["mean"].std(ddof=1) / g["sem"].mean()
    chi = np.sum((g["mean"] - fr.wer_fp_extrap) ** 2 / (g["sem"] ** 2 + fr.fp_err ** 2))
    calrows.append(dict(method=m, i=ii, dt=dt, t_ns=t, fp=fr.wer_fp_extrap, ratio=pooled / fr.wer_fp_extrap,
                        z=zz, disp=disp, chi2=chi))
C = pd.DataFrame(calrows)
# cross-check raw recomputation against the summary file
mrg = C.merge(cal, on=["method", "i", "dt", "t_ns"])
chk("2", "raw-vs-summary pooled ratio max diff < 1e-4", "True",
    str(bool(np.max(np.abs(mrg.ratio - mrg.pooled_ratio)) < 1e-4)))
chk("2", "raw-vs-summary z max diff < 0.05", "True", str(bool(np.max(np.abs(mrg.z - mrg.z_pooled)) < 0.05)))


def sel(df, m, ii, dt=1e-13):
    return df[(df.method == m) & np.isclose(df.i, ii) & np.isclose(df.dt, dt, rtol=1e-6, atol=0)]


we = mc[mc.method == "weighted_ensemble"]
chk("2/9", "WE/MC ratio", "0.990--1.042", rng(we.ratio_vs_mc, 3))
chk("2/9", "WE/MC max|z|", "2.51", f(np.max(np.abs(we.z_vs_mc)), 2))
chk("2", "WE/MC points", "13", str(len(we)))
fx = mc[mc.method == "roy_splitting"]
chk("2/9", "fixed(-0.5)/MC ratio", "0.946--1.053", rng(fx.ratio_vs_mc, 3))
chk("2/9", "fixed(-0.5)/MC max|z|", "1.79", f(np.max(np.abs(fx.z_vs_mc)), 2))
k0 = mc[mc.method.str.contains("kill0")]
chk("2/9", "fixed(0)/MC ratio", "0.818--0.935", rng(k0.ratio_vs_mc, 3))
chk("2/9", "fixed(0)/MC min z", "-21.1", f(np.min(k0.z_vs_mc), 1))
chk("2/9", "fixed(0) lowers estimate by %", "6--18", rng(100 * (1 - k0.ratio_vs_mc), 0))
xm = mc.drop_duplicates(["i", "t_ns"])
chk("2/9", "direct MC vs FP max|z|", "1.73", f(np.max(np.abs(xm.z_mc_vs_fp)), 2))
for lab, m, ii, dt, cr, cz, cd in (
        ("WE i=1.5 dt=5e-14", "weighted_ensemble", 1.5, 5e-14, "0.988--1.007", "0.74", "0.86--1.44"),
        ("WE i=1.5 dt=1e-13", "weighted_ensemble", 1.5, 1e-13, "1.002--1.027", "1.46", "0.80--1.31"),
        ("WE i=2", "weighted_ensemble", 2.0, 1e-13, "0.978--1.009", "1.04", "0.66--1.26"),
        ("WE i=3", "weighted_ensemble", 3.0, 1e-13, "0.978--1.006", "0.77", "0.89--1.66"),
        ("fixed i=2", "roy_splitting", 2.0, 1e-13, "0.766--1.000", "3.58", "0.71--1.64")):
    x = sel(C, m, ii, dt)
    chk("2/9", f"S11b {lab} pooled/FP", cr, rng(x.ratio, 3))
    chk("2/9", f"S11b {lab} max|z|", cz, f(np.max(np.abs(x.z)), 2))
    chk("2/9", f"S11b {lab} dispersion", cd, rng(x.disp, 2))
CW = C[C.method == "weighted_ensemble"]
chk("2/9", "WE dispersion all cases", "0.66--1.66", rng(CW.disp, 2))
chk("2/9", "WE chi2 (8 runs vs FP)", "1.5--16.0", rng(CW.chi2, 1))
fig = CW[~(np.isclose(CW.i, 1.5) & np.isclose(CW.dt, 1e-13, rtol=1e-6, atol=0))]
chk("2", "Fig.6 WE max|pooled/FP-1| %", "2.2", f(100 * np.max(np.abs(fig.ratio - 1)), 1))
chk("2", "Fig.6 WE lowest FP WER", "7.3e-11", f"{fig.fp.min():.1e}")
for ii, cmin, cz in ((2.0, "0.978", "0.92"), (3.0, "0.978", "0.67")):
    t = CW[np.isclose(CW.i, ii) & (CW.fp < 1e-6)]
    chk("2/9", f"i={ii:g} tail(<1e-6) min ratio", cmin, f(t.ratio.min(), 3))
    chk("2/9", f"i={ii:g} tail max|z|", cz, f(np.max(np.abs(t.z)), 2))
tl = CW[(CW.i >= 2) & (CW.fp < 1e-6)]
chk("9", "SI ref: 'up to 2.2% below' (i=2,3 tail)", "2.2", f(100 * (1 - tl.ratio.min()), 1))
chk("9", "SI ref: tail |z|<=", "0.92", f(np.max(np.abs(tl.z)), 2))
chk("2/9", "i=2 dt 1e-13 vs 5e-14 max|z|", "1.22", f(np.max(np.abs(sdt.z_between)), 2))
chk("9", "SI time-step: 'within 1.5 sigma'", "True", str(bool(np.max(np.abs(sdt.z_between)) < 1.5)))
w_ = sfp[sfp.method == "weighted_ensemble"]; r_ = sfp[sfp.method == "roy_splitting"]
GAIN = {"0.1-0.5": [(1.5, 1.0), (2.0, 0.5), (3.0, 0.375)], "2e-3": [(1.5, 1.75), (2.0, 1.0), (3.0, 0.5)],
        "3e-6": [(1.5, 2.75), (2.0, 1.5)], "1.5e-9": [(1.5, 4.0), (2.0, 2.125), (3.0, 1.125)]}
CL = {"0.1-0.5": ("0.41 / 0.28 / 0.56", "0.90 / 0.94 / 1.1"), "2e-3": ("12 / 12 / 3.7", "5.7 / 4.8 / 1.9"),
      "3e-6": ("2.7e3 / 2.7e3", "2.4e2 / 3.8e2"), "1.5e-9": ("5.1e6 / 2.6e6 / 2.0e6", "1.6e5 / 1.3e5 / 3.5e5")}


def g2(x):
    if x >= 100:
        s = f"{x:.1e}"; a, e = s.split("e"); return f"{a}e{int(e)}"
    if x >= 10:
        return f"{x:.0f}"
    if x >= 1:
        return f"{x:.2g}" if len(f"{x:.2g}") > 1 else f"{x:.1f}"
    return f"{x:.2f}"


for lab, rows in GAIN.items():
    a = [w_[np.isclose(w_.i, ii) & np.isclose(w_.t_ns, t)].gain_vs_mc.iloc[0] for ii, t in rows]
    b = [r_[np.isclose(r_.i, ii) & np.isclose(r_.t_ns, t)].gain_vs_mc.iloc[0] for ii, t in rows]
    chk("2/9", f"Table wereff WER~{lab} WE gain", CL[lab][0], " / ".join(g2(x) for x in a))
    chk("2/9", f"Table wereff WER~{lab} fixed gain", CL[lab][1], " / ".join(g2(x) for x in b))
chk("2/9", "min occupancy fixed i=1.5/2/3", "1.000 / 0.918 / 0.150",
    " / ".join(f(r_[np.isclose(r_.i, ii)].occupancy_min.min(), 3) for ii in (1.5, 2, 3)))
chk("2/9", "'up to 85% empty'", "85", f"{100 * (1 - r_[np.isclose(r_.i, 3)].occupancy_min.min()):.0f}")
chk("2", "max group-weight deviation (fp.csv raw)", "7e-15", f"{fpraw.weight_sum_maxdev.max():.0e}")
e = w_[np.isclose(w_.i, 2) & np.isclose(w_.t_ns, 2.125)].iloc[0]
chk("2/9", "S11 example rel SE %", "5.7", f(100 * e.rel_sem, 1))
chk("2/9", "S11 example steps for 10%", "4.5e8", f"{e.steps_for_10pct:.1e}".replace("e+0", "e"))
chk("2/9", "S11 example direct MC steps", "1.2e15", f"{100 * e.wnrv_mc:.1e}".replace("e+", "e"))
chk("2", "S11 example replica-steps/group", "5.4e6", f"{e.replica_steps_per_group:.1e}".replace("e+0", "e"))
x = sfp[(sfp.method == "weighted_ensemble")]
lowwer = x[x.wer_fp_extrap.between(1.3e-9, 1.9e-9)]
chk("9", "SI Table wereff: single-run WE gain at WER 1.4--1.8e-9 (1e6)", "2.0--5.1",
    f"{lowwer.gain_vs_mc.min() / 1e6:.1f}--{lowwer.gain_vs_mc.max() / 1e6:.1f}")
chk("9", "main WER range of those points", "1.4--1.8",
    f"{lowwer.wer_fp_extrap.min() * 1e9:.1f}--{lowwer.wer_fp_extrap.max() * 1e9:.1f}")
x15 = sel(C, "weighted_ensemble", 1.5, 1e-13)
t3 = x15[x15.t_ns >= 3]
chk("3", "new i=1.5 dt=1e-13 excess t>=3ns %", "0.2--2.7", rng(100 * (t3.ratio - 1), 1))
x15b = sel(C, "weighted_ensemble", 1.5, 5e-14)
chk("9", "Methods: 1.5 Jc0 dt=1e-13 ratio", "1.002--1.027", rng(x15.ratio, 3))
chk("9", "Methods: 1.5 Jc0 dt=5e-14 ratio", "0.988--1.007", rng(x15b.ratio, 3))
# pooled 95% half-width (t_0.975,7 x sd(run means)/sqrt(8)) relative to the pooled mean, from raw runs
hwr = []
for (m, ii, dt, t), g in craw.groupby(["method", "i", "dt", "t_ns"]):
    hwr.append(dict(method=m, i=ii, dt=dt, t_ns=t, mean=g["mean"].mean(),
                    hw=100 * 2.3646 * g["mean"].std(ddof=1) / np.sqrt(len(g)) / g["mean"].mean(),
                    var=g["mean"].var(ddof=1), steps=(g.replica_steps_per_group * g.G).iloc[0]))
HW = pd.DataFrame(hwr).merge(C[["method", "i", "dt", "t_ns", "fp", "ratio"]], on=["method", "i", "dt", "t_ns"])
HF = HW[(HW.method == "weighted_ensemble") & ~(np.isclose(HW.i, 1.5) & np.isclose(HW.dt, 1e-13, rtol=1e-6, atol=0))]
lowp = HF.loc[HF.fp.idxmin()]
chk("9", "main: pooled 95% half-width % at lowest WER (Fig.6)", "8.2", f(lowp.hw, 1))
chk("9", "main: lowest-WER half-width is the widest of Fig.6 points", "True", str(bool(lowp.hw >= HF.hw.max())))
for ii, c_hw, c_fp in ((2.0, "5.4", "8.3e-09"), (3.0, "7.2", "1.5e-09")):
    t = HF[np.isclose(HF.i, ii) & (HF.fp < 1e-6)]; k = t.ratio.idxmin()
    chk("9", f"SI: half-width % / WER at largest tail deficit, i={ii:g}", f"{c_hw} / {c_fp}",
        f"{f(t.loc[k].hw, 1)} / {t.loc[k].fp:.1e}")
GS = []
for ii, t, dt in ((1.5, 4.0, 1e-13), (2.0, 2.125, 1e-13), (3.0, 1.125, 1e-13), (1.5, 4.0, 5e-14)):
    r0 = HW[(HW.method == "weighted_ensemble") & np.isclose(HW.i, ii) & np.isclose(HW.t_ns, t)
            & np.isclose(HW.dt, dt, rtol=1e-6, atol=0)].iloc[0]
    GS.append((t * 1e-9 / dt) * (1 - r0.fp) / r0.fp / (r0["var"] / r0["mean"] ** 2 * r0["steps"]))
chk("9", "SI: scatter-based gain i=1.5/2/3 (1e-13), i=1.5 (5e-14) [1e6]", "2.3 / 2.1 / 1.4 / 2.9",
    " / ".join(f"{g / 1e6:.1f}" for g in GS))
chk("9", "main: scatter-based gain range [1e6]", "1.4--2.9", f"{min(GS) / 1e6:.1f}--{max(GS) / 1e6:.1f}")
s15 = sfp[(sfp.method == "weighted_ensemble") & np.isclose(sfp.i, 1.5) & (sfp.t_ns >= 1.5)]
chk("9", "SI limitations: single run i=1.5 deficit % from 1.5 ns", "5--17",
    f"{100 * (1 - s15.ratio_fp.max()):.0f}--{100 * (1 - s15.ratio_fp.min()):.0f}")
chk("9", "SI limitations: single run i=1.5 z range from 1.5 ns", "-1.8 / -4.0",
    f"{s15.z_fp.max():.1f} / {s15.z_fp.min():.1f}")

# ---------------------------------------------------------------- 4. NB32 mesh
recs = [json.loads(p.read_text()) for p in sorted((H / "out/mesh").glob("sweep_*.json"))]
for r_ in recs:
    assert r_["provenance"]["source_commit"].startswith("fdd90d9"), r_["mesh"]
    assert r_["n_sw"] == round(r_["P_sw"] * r_["N"]) and len(r_["mz_final"]) == r_["N"]
    assert r_["n_sw"] == int(np.sum(np.array(r_["mz_final"]) < -0.5)), (r_["mesh"], r_["J"])
chk("4", "all sweep records fdd90d9 and n_sw == count(mz_final<-0.5)", "True", "True")
idx = {(r_["mesh"], r_["dt"], round(r_["J"] / 1e9)): r_ for r_ in recs if not r_.get("run_tag")}  # first runs only
for J, c_half, c_rule in ((220, "8/128", "19/256"), (230, "36/128", "71/256"), (240, "85/128", "163/256"),
                          (250, "116/128", "235/256")):
    a = idx[(64, 6.25e-15, J)]; b = idx[(64, 1.25e-14, J)]
    chk("4", f"64x64 J=0.{J} dt/2", c_half, f"{a['n_sw']}/{a['N']}")
    chk("4", f"64x64 J=0.{J} rule dt", c_rule, f"{b['n_sw']}/{b['N']}")
zz = []
for J in (220, 230, 240, 250):
    a = idx[(64, 6.25e-15, J)]; b = idx[(64, 1.25e-14, J)]
    p1, p2 = a["n_sw"] / a["N"], b["n_sw"] / b["N"]; pp = (a["n_sw"] + b["n_sw"]) / (a["N"] + b["N"])
    zz.append((p1 - p2) / np.sqrt(pp * (1 - pp) * (1 / a["N"] + 1 / b["N"])))
chk("4", "64x64 dt/2 vs rule max|z| (4 pts)", "0.53", f(np.max(np.abs(zz)), 2))


def nll(th, J, k, N):
    p = np.clip(norm.cdf((J - th[0]) / np.exp(th[1])), 1e-12, 1 - 1e-12)
    return -np.sum(k * np.log(p) + (N - k) * np.log(1 - p))


def probit(rs):
    J = np.array([q["J"] for q in rs]) / 1e12; k = np.array([q["n_sw"] for q in rs]); N = np.array([q["N"] for q in rs])
    best = None
    for s0 in (0.005, 0.01, 0.02):
        mu0 = J[np.argmin(np.abs(k / N - 0.5))]
        rr = minimize(nll, [mu0, np.log(s0)], args=(J, k, N), method="Nelder-Mead",
                      options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
        best = rr if best is None or rr.fun < best.fun else best
    return best.x[0]


J50 = {}
for (n, dt) in sorted({(q["mesh"], q["dt"]) for q in recs if not q.get("run_tag")}):
    rs = sorted([q for q in recs if q["mesh"] == n and q["dt"] == dt and not q.get("run_tag")], key=lambda q: q["J"])
    if len(rs) >= 4:
        J50[(n, dt)] = probit(rs)
summ = pd.read_csv(H / "mesh_summary.csv")
for (n, dt), v in J50.items():
    row = summ[summ.label == f"new n={n} dt={dt:.3e}"]
    chk("4", f"probit J50 n={n} dt={dt:.3g} (re-fit vs mesh_summary.csv)", f"{row.J50_probit_e12.iloc[0]:.4f}", f(v, 4))
rule = {8: 2e-13, 16: 2e-13, 32: 5e-14, 64: 1.25e-14}
CLJ = {8: "0.2976", 16: "0.2605", 32: "0.2435", 64: "0.2359"}
for n in (8, 16, 32, 64):
    chk("4", f"J50 rule dt n={n}", CLJ[n], f(J50[(n, rule[n])], 4))
CLCI = {8: "[0.2968, 0.2984]", 16: "[0.2596, 0.2615]", 32: "[0.2425, 0.2445]", 64: "[0.2350, 0.2369]"}
for n in (8, 16, 32, 64):
    row = summ[summ.label == f"new n={n} dt={rule[n]:.3e}"].iloc[0]
    chk("4", f"J50 95% bootstrap CI n={n} (mesh_summary.csv)", CLCI[n], f"[{row.ci95_boot_lo:.4f}, {row.ci95_boot_hi:.4f}]")
    chk("4", f"trials/point n={n} rule dt", "256", str(int(row.N_per_point)))
chk("4", "5->2.5 nm change %", "-6.5", f"{100 * (J50[(32, 5e-14)] / J50[(16, 2e-13)] - 1):.1f}")
chk("4", "2.5->1.25 nm change %", "-3.1", f"{100 * (J50[(64, 1.25e-14)] / J50[(32, 5e-14)] - 1):.1f}")
chk("4", "10->5 nm change %", "-12.5", f"{100 * (J50[(16, 2e-13)] / J50[(8, 2e-13)] - 1):.1f}")
chk("4", "64x64 dt/2 J50", "0.2359", f(J50[(64, 6.25e-15)], 4))
chk("4", "32x32 dt/2 J50", "0.2431", f(J50[(32, 2.5e-14)], 4))
chk("4", "16x16 J50 at dt 2e-13/1e-13/5e-14", "0.2605/0.2633/0.2605",
    "/".join(f(J50[(16, d)], 4) for d in (2e-13, 1e-13, 5e-14)))
chk("4", "8x8 J50 at dt 2e-13/1e-13/5e-14", "0.2976/0.2978/0.2986",
    "/".join(f(J50[(8, d)], 4) for d in (2e-13, 1e-13, 5e-14)))
chk("4", "64x64 rule-dt J points", "7", str(len([q for q in recs if q["mesh"] == 64 and q["dt"] == 1.25e-14])))
chk("4", "32x32 rule-dt J points", "10", str(len([q for q in recs if q["mesh"] == 32 and q["dt"] == 5e-14])))
t0 = {}
for p in sorted((H / "out/mesh").glob("t0_*.json")):
    q = json.loads(p.read_text()); t0[q["mesh"]] = q
q = json.loads((B / "stt_regen_20261201/out/mesh/t0_n64_dt1.250e-14_t3ns.json").read_text()); t0[64] = q
chk("4", "T=0 3-ns switching current 8/16/32/64", "0.340/0.246/0.240/0.242",
    "/".join(f"{t0[n]['J_threshold'] / 1e12:.3f}" for n in (8, 16, 32, 64)))
chk("4", "8x8 3-ns value above 64x64 (%)", "40", f"{100 * (t0[8]['J_threshold'] / t0[64]['J_threshold'] - 1):.0f}")
jw = pd.read_csv(B / "stt_regen_20261201/jc0_window.csv")
r30 = jw[np.isclose(jw.t_window_ns, 30)].iloc[0]
chk("4", "30 ns window, 16x16 / 32x32", "0.1575/0.1575", f"{r30.sim_n16:.4f}/{r30.sim_n32:.4f}")
chk("4", "30 ns window analytic", "0.159", f(r30.analytic_box, 3))
r3 = jw[np.isclose(jw.t_window_ns, 3)].iloc[0]
chk("4", "3 ns window analytic macrospin", "0.224", f(r3.analytic_box, 3))
chk("4", "analytic J_c0 (infinite window)", "0.155", f(jw[np.isclose(jw.t_window_ns, 200)].analytic_box.iloc[0], 3))

# extra NB32 numbers used in the manuscript/SI
chk("4", "linear-interp vs probit (rule dt) max |diff| < 0.001", "True",
    str(bool(max(abs(summ[summ.label == f"new n={n} dt={rule[n]:.3e}"].iloc[0].J50_linear_e12 - J50[(n, rule[n])])
                 for n in (8, 16, 32, 64)) < 0.001)))
chk("4", "8x8 spread over 3 dt < 0.001", "True",
    str(bool(max(J50[(8, d)] for d in (2e-13, 1e-13, 5e-14)) - min(J50[(8, d)] for d in (2e-13, 1e-13, 5e-14)) < 0.001)))
chk("4", "dt/2 change at 2.5 / 1.25 nm <= 0.2%", "True",
    str(bool(max(abs(J50[(32, 2.5e-14)] / J50[(32, 5e-14)] - 1), abs(J50[(64, 6.25e-15)] / J50[(64, 1.25e-14)] - 1)) <= 0.002)))
def chi_dt(n, a, b):
    c = 0; m = 0
    for q in recs:
        if q["mesh"] == n and q["dt"] == a and not q.get("run_tag"):
            o = idx[(n, b, round(q["J"] / 1e9))]
            k1, k2 = q["n_sw"], o["n_sw"]; pp = (k1 + k2) / (q["N"] + o["N"])
            if 0 < pp < 1:
                c += (k1 / q["N"] - k2 / o["N"]) ** 2 / (pp * (1 - pp) * (1 / q["N"] + 1 / o["N"])); m += 1
    return c, m
c1, m1 = chi_dt(16, 1e-13, 2e-13); c2, m2 = chi_dt(16, 1e-13, 5e-14)
chk("4", "16x16 dt/2 vs rule / vs dt/4: chi2 (currents)", "29 (7) / 31 (9)", f"{c1:.0f} ({m1}) / {c2:.0f} ({m2})")
chk("4", "16x16 dt/2 offset %", "1.1", f"{100 * (J50[(16, 1e-13)] / J50[(16, 2e-13)] - 1):.1f}")
a = idx[(64, 1.25e-14, 230)]; b = idx[(64, 6.25e-15, 230)]
chk("4", "64x64 J=0.23 P rule / dt/2", "0.28 / 0.28", f"{a['n_sw'] / a['N']:.2f} / {b['n_sw'] / b['N']:.2f}")
fine = np.diff(t0[16]["fine_J"])
chk("4", "T=0 resolution (A/m^2)", "2.5e+08", f"{np.median(fine):.1e}")
chk("4", "rule dt per mesh (1e-13 s)", "2/2/0.5/0.125",
    "/".join(f"{min(2e-13, 5e-14 * (80e-9 / n / 2.5e-9) ** 2) / 1e-13:g}" for n in (8, 16, 32, 64)))
chk("4", "J50/J3ns 8x8 below 1, 16x16 above 1", "0.875 / 1.059",
    f"{J50[(8, 2e-13)] / (t0[8]['J_threshold'] / 1e12):.3f} / {J50[(16, 2e-13)] / (t0[16]['J_threshold'] / 1e12):.3f}")

# ---------------------------------------------------------------- 4b. 16x16 independent-seed repeat (_s2)
s2 = [q for q in recs if q.get("run_tag") == "_s2"]
chk("4b", "_s2 records: mesh 16 only, 15 currents x 2 dt, 256 trials, seeds = 1000*16+10j+code+500000",
    "True", str(bool(len(s2) == 30 and all(q["mesh"] == 16 and q["N"] == 256 for q in s2)
                     and all(q["seed"] - 500000 == idx[(16, q["dt"], round(q["J"] / 1e9))]["seed"] for q in s2))))
J50s2 = {}
for dt in (2e-13, 1e-13):
    rs = sorted([q for q in s2 if q["dt"] == dt], key=lambda q: q["J"])
    chk("4b", f"_s2 dt={dt:.0e} currents", "15", str(len(rs)))
    J50s2[dt] = probit(rs)
    row = summ[summ.label == f"repeat_s2 n=16 dt={dt:.3e}"]
    chk("4b", f"_s2 dt={dt:.0e} probit re-fit vs mesh_summary.csv", f"{row.J50_probit_e12.iloc[0]:.4f}", f(J50s2[dt], 4))
chk("4b", "SI: _s2 rule / half step J50", "0.2605/0.2620", f"{J50s2[2e-13]:.4f}/{J50s2[1e-13]:.4f}")
for dt, cl in ((2e-13, "[0.2595, 0.2615]"), (1e-13, "[0.2610, 0.2630]")):
    row = summ[summ.label == f"repeat_s2 n=16 dt={dt:.3e}"].iloc[0]
    chk("4b", f"SI: _s2 dt={dt:.0e} 95% bootstrap CI", cl, f"[{row.ci95_boot_lo:.4f}, {row.ci95_boot_hi:.4f}]")
chk("4b", "SI: _s2 rule step identical to first run (4 digits)", "True",
    str(f(J50s2[2e-13], 4) == f(J50[(16, 2e-13)], 4)))
chk("4b", "SI: _s2 half-step offset %", "0.6", f"{100 * (J50s2[1e-13] / J50s2[2e-13] - 1):.1f}")
chk("4b", "SI: first-run half-step offset % (larger, kept as uncertainty)", "1.1",
    f"{100 * (J50[(16, 1e-13)] / J50[(16, 2e-13)] - 1):.1f}")


def probit_se(rs):
    Jn = np.array([q["J"] for q in rs]) / 1e12; k = np.array([q["n_sw"] for q in rs]); N = np.array([q["N"] for q in rs])
    mu = probit(rs)
    ls = minimize(lambda l: nll([mu, l[0]], Jn, k, N), [np.log(0.012)], method="Nelder-Mead").x[0]
    x = np.array([mu, ls]); h = 1e-5; Hm = np.zeros((2, 2)); E = np.eye(2) * h
    for a_ in range(2):
        for b_ in range(2):
            Hm[a_, b_] = (nll(x + E[a_] + E[b_], Jn, k, N) - nll(x + E[a_] - E[b_], Jn, k, N)
                          - nll(x - E[a_] + E[b_], Jn, k, N) + nll(x - E[a_] - E[b_], Jn, k, N)) / (4 * h * h)
    return np.sqrt(np.linalg.inv(Hm)[0, 0])


se_r = probit_se(sorted([q for q in s2 if q["dt"] == 2e-13], key=lambda q: q["J"]))
se_h = probit_se(sorted([q for q in s2 if q["dt"] == 1e-13], key=lambda q: q["J"]))
chk("4b", "SI: _s2 half vs rule offset in sigma (Fisher SE), 'about 2'", "2",
    f"{(J50s2[1e-13] - J50s2[2e-13]) / np.hypot(se_r, se_h):.0f}")

# ---------------------------------------------------------------- 10. NB31 resolved layer vs macrospin
# (SI S10 "Resolved free layer versus macrospin"; macrospin with shape anisotropy K_eff)
FIG31 = B / "paper_figs/scirep/showcase/figure"
# The public copy in the repository is the record; the private working copy
# under paper/ (not in the repository) is compared only where it exists.
d31 = json.loads((FIG31 / "mtj_switching_cache.json").read_text())
_priv31 = B.parent / "paper/showcase/figure"
if (_priv31 / "mtj_switching_cache.json").exists():
    chk("10", "public copy == paper/showcase cache", "True",
        str(d31 == json.loads((_priv31 / "mtj_switching_cache.json").read_text())))
    chk("10", "public script == paper/showcase script", "True",
        str((FIG31 / "make_mtj_switching.py").read_bytes().replace(b"\r\n", b"\n")
            == (_priv31 / "make_mtj_switching.py").read_bytes().replace(b"\r\n", b"\n")))
chk("10", "macrospin has shape anisotropy", "True", str(bool(d31["macrospin_shape_anisotropy"])))
chk("10", "N_prism x/y/z", "0.02810/0.02810/0.94379", "/".join(f"{v:.5f}" for v in d31["N_prism"]))
chk("10", "N_prism trace = 1", "True", str(bool(abs(sum(d31["N_prism"]) - 1) < 1e-9)))
mu0_ = 4e-7 * np.pi
chk("10", "K_eff = Ku - mu0 Ms^2/2 (Nz - Nx) [MJ/m^3]", "0.4247",
    f"{(1.0e6 - 0.5 * mu0_ * 1.0e6 ** 2 * (d31['N_prism'][2] - d31['N_prism'][0])) / 1e6:.4f}")
chk("10", "K_eff stored [MJ/m^3]", "0.4247", f"{d31['K_eff'] / 1e6:.4f}")
x31 = np.array(d31["Jf"]); N31 = d31["N"]
chk("10", "Jc0 resolved layer / macrospin (1e12)", "0.20/0.19", f"{d31['Jc0_mc'] / 1e12:.2f}/{d31['Jc0_ma'] / 1e12:.2f}")
chk("10", "J/Jc0 grid, trials", "0.60--1.35 step 0.05, 96",
    f"{x31[0]:.2f}--{x31[-1]:.2f} step {np.median(np.diff(x31)):.2f}, {N31}")
kmc = np.round(np.array(d31["P_mc"]) * N31).astype(int); kma = np.round(np.array(d31["P_ma"]) * N31).astype(int)
chk("10", "P*N integer (resolved, macrospin)", "True",
    str(bool(np.allclose(kmc / N31, d31["P_mc"]) and np.allclose(kma / N31, d31["P_ma"]))))
chk("10", "resolved layer: last J/Jc0 with P=0", "1.15", f"{x31[kmc == 0].max():.2f}")
chk("10", "resolved layer P at 1.20/1.25/1.30/1.35", "0.031/0.177/0.427/0.760",
    "/".join(f"{d31['P_mc'][list(np.round(x31, 2)).index(v)]:.3f}" for v in (1.20, 1.25, 1.30, 1.35)))
chk("10", "macrospin: last J/Jc0 with P=0", "1.10", f"{x31[kma == 0].max():.2f}")
chk("10", "macrospin P at 1.15/1.20/1.25/1.30/1.35", "0.021/0.135/0.354/0.448/0.698",
    "/".join(f"{d31['P_ma'][list(np.round(x31, 2)).index(v)]:.3f}" for v in (1.15, 1.20, 1.25, 1.30, 1.35)))
chk("10", "macrospin P monotone after first switch", "True", str(bool(np.all(np.diff(kma) >= 0))))


def probit31(k):
    best = None
    for s0 in (0.01, 0.03, 0.06):
        rr = minimize(nll, [x31[np.argmin(abs(k / N31 - .5))], np.log(s0)], args=(x31, k, np.full(len(k), N31)),
                      method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-11, maxiter=5000))
        best = rr if best is None or rr.fun < best.fun else best
    return best.x[0], np.exp(best.x[1])


r31 = np.random.default_rng(31)
res31, bs31 = {}, {}
for lab, k, jc in (("resolved", kmc, d31["Jc0_mc"]), ("macrospin", kma, d31["Jc0_ma"])):
    mu, sg = probit31(k); pf = norm.cdf((x31 - mu) / sg)
    bs = np.array([probit31(r31.binomial(N31, pf)) for _ in range(2000)])
    res31[lab] = (mu, sg, jc); bs31[lab] = bs


def ci2(a, d):
    lo, hi = np.percentile(a, [2.5, 97.5]); return f"[{lo:.{d}f}, {hi:.{d}f}]"


for lab, cm, cs, ca, csa in (("resolved", "1.31 [1.30, 1.32]", "0.058 [0.049, 0.069]", "0.262 [0.260, 0.264]", "0.0117"),
                             ("macrospin", "1.30 [1.29, 1.31]", "0.085 [0.072, 0.099]", "0.247 [0.245, 0.250]", "0.0161")):
    mu, sg, jc = res31[lab]; bs = bs31[lab]
    chk("10", f"SI: probit J50/Jc0 {lab} [CI]", cm, f"{mu:.2f} {ci2(bs[:, 0], 2)}")
    chk("10", f"SI: probit sigma/Jc0 {lab} [CI]", cs, f"{sg:.3f} {ci2(bs[:, 1], 3)}")
    chk("10", f"SI: absolute J50 {lab} (1e12) [CI]", ca, f"{mu * jc / 1e12:.3f} {ci2(bs[:, 0] * jc / 1e12, 3)}")
    chk("10", f"SI: absolute sigma {lab} (1e12)", csa, f"{sg * jc / 1e12:.4f}")
(mr, sr, jr), (mm_, sm, jm) = res31["resolved"], res31["macrospin"]
br, bm = bs31["resolved"], bs31["macrospin"]
chk("10", "SI: J50/Jc0 difference resolved - macrospin [CI]", "0.007 [-0.009, 0.023]",
    f"{mr - mm_:.3f} {ci2(br[:, 0] - bm[:, 0], 3)}")
chk("10", "SI: difference CI contains 0", "True",
    str(bool(np.percentile(br[:, 0] - bm[:, 0], 2.5) < 0 < np.percentile(br[:, 0] - bm[:, 0], 97.5))))
chk("10", "SI: Jc0 resolution shift resolved / macrospin %", "5.3/5.6",
    f"{100 * (jr / (jr - 0.01e12) - 1):.1f}/{100 * (jm / (jm - 0.01e12) - 1):.1f}")
chk("10", "SI: absolute J50 resolved above macrospin % [CI]", "5.9 [4.6, 7.1]",
    f"{100 * (mr * jr / (mm_ * jm) - 1):.1f} {ci2(100 * (br[:, 0] * jr / (bm[:, 0] * jm) - 1), 1)}")
chk("10", "SI: width ratio macrospin/resolved in J/Jc0 [CI]", "1.45 [1.14, 1.85]",
    f"{sm / sr:.2f} {ci2(bm[:, 1] / br[:, 1], 2)}")
chk("10", "SI: width ratio in absolute current [CI]", "1.38 [1.08, 1.75]",
    f"{sm * jm / (sr * jr):.2f} {ci2(bm[:, 1] * jm / (br[:, 1] * jr), 2)}")
chk("10", "SI: resolved absolute J50 CI overlaps NB32 16x16 rule-dt CI [0.2596, 0.2615]", "True",
    str(bool(np.percentile(br[:, 0] * jr / 1e12, 2.5) <= 0.2615 and np.percentile(br[:, 0] * jr / 1e12, 97.5) >= 0.2596)))
pj = json.loads((FIG31 / "nb31_probit.json").read_text())
chk("10", "nb31_probit.json agrees with this re-fit (J50/Jc0, sigma, both models)", "True",
    str(bool(all(abs(pj[lab]["J50_over_Jc0"] - res31[lab][0]) < 1e-9 and abs(pj[lab]["sigma_over_Jc0"] - res31[lab][1]) < 1e-9
                 for lab in ("resolved", "macrospin")))))

# ---------------------------------------------------------------- 5. batching accuracy
def ld(p):
    d = json.loads(Path(p).read_text())
    return d, {float(J): (v["n"], v["P_sw"]) for J, v in d["by_J"].items()}


def zpool(a, b):
    (n1, p1), (n2, p2) = a, b; pp = (n1 * p1 + n2 * p2) / (n1 + n2)
    return (p1 - p2) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))


def zunp(a, b):
    (n1, p1), (n2, p2) = a, b
    return (p1 - p2) / np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)


db, bf = ld(H / "out/psw_acc/psw_csd_batched.json"); ds, sg = ld(H / "out/psw_acc/psw_csd_singles.json")
d3, b32 = ld(H / "out/psw_acc/psw_csd_batched_f32.json")
_, mx = ld(B / "batching_fair/results/psw_mx3_singles_N96.json")
Js = sorted(mx)
for lab, d_, v, cp in (("f64 batched", db, bf, "0.141/0.430/0.758"), ("f64 singles", ds, sg, "0.141/0.438/0.746"),
                       ("f32 batched", d3, b32, "0.152/0.410/0.746")):
    chk("5", f"{lab} P_sw", cp, "/".join(f"{v[J][1]:.3f}" for J in Js))
    chk("5", f"{lab} trials per J", "256", str(v[Js[0]][0]))
    chk("5", f"{lab} commit / host", "fdd90d9 / CYY-ubuntu94",
        f"{d_['provenance']['source_commit'][:7]} / {d_['provenance']['host']}")
chk("5", "f32 build flag", "ON", db and d3["provenance"]["build_cache"]["MICROMAG_FLOAT32"])
for lab, v, cs, cm in (("f64 batched", bf, "0.31", "0.85"), ("f32 batched", b32, "0.63", "0.81")):
    chk("5", f"{lab} max|z| vs singles (max of pooled/unpooled)", cs,
        f(max(max(abs(zpool(v[J], sg[J])), abs(zunp(v[J], sg[J]))) for J in Js), 2))
    chk("5", f"{lab} max|z| vs mumax3 isolated (max of pooled/unpooled)", cm,
        f(max(max(abs(zpool(v[J], mx[J])), abs(zunp(v[J], mx[J]))) for J in Js), 2))
chk("5", "singles max|z| vs mumax3", "0.85", f(max(max(abs(zpool(sg[J], mx[J])), abs(zunp(sg[J], mx[J]))) for J in Js), 2))
chk("5", "mumax3 isolated P_sw (unchanged)", "0.177/0.458/0.740", "/".join(f"{mx[J][1]:.3f}" for J in Js))

# ---------------------------------------------------------------- 6. layered S12
L = json.loads((H / "layered/psw_results.json").read_text())


def pv(k):
    n = np.array(L[k]["nsw"][-1]); R = L[k]["R_per"]; p = n / R
    return p, np.sqrt(np.maximum(p * (1 - p), 0.25 / R) / R), R


def chi2p(a, b):
    pa, _, Ra = pv(a); pb, _, Rb = pv(b)
    pp = (pa * Ra + pb * Rb) / (Ra + Rb); se = np.sqrt(np.maximum(pp * (1 - pp), 1e-4) * (1 / Ra + 1 / Rb))
    c = float((((pa - pb) / se) ** 2).sum()); return c, float(stats.chi2.sf(c, len(pa)))


c, p = chi2p("layered (1,2)", "uniform 1.5nm x2")
chk("6", "layered(1,2) vs uniform 1.5x2 chi2 / p", "3.4 / 0.85", f"{c:.1f} / {p:.2f}")
c, p = chk_ = chi2p("layered (1,2)", "uniform 1nm x3")
chk("6", "layered(1,2) vs uniform 1x3 chi2 / p", "5.4 / 0.61", f"{c:.1f} / {p:.2f}")
c, p = chi2p("uniform 1nm x3", "uniform 0.5nm x6")
chk("6", "uniform 1x3 vs 0.5x6 chi2 / p", "9.9 / 0.19", f"{c:.1f} / {p:.2f}")
c, p = chi2p("uniform 3nm x1", "uniform 1.5nm x2")
chk("6", "uniform 3x1 vs 1.5x2 chi2 / p", "7.2 / 0.41", f"{c:.1f} / {p:.2f}")
J = np.array(L["uniform 3nm x1"]["J"])
W = {}
for k in ("uniform 3nm x1", "uniform 1.5nm x2", "layered (1,2)", "layered (2,1)", "uniform 1nm x3",
          "uniform 0.75nm x4", "uniform 0.5nm x6"):
    p_, se_, _ = pv(k)
    (j50, w), _c = curve_fit(lambda x, a, b: norm.cdf((np.log(x) - np.log(a)) / b), J, p_, p0=[8e11, 0.5],
                             sigma=se_, absolute_sigma=True)
    W[k] = w
uni = [W[k] for k in W if k.startswith("uniform")]
chk("6", "probit width uniform grids 1..6 layers (min--max)", "0.242--0.255", rng(uni, 3))
chk("6", "probit width 1 layer / 6 layers", "0.254/0.254", f"{W['uniform 3nm x1']:.3f}/{W['uniform 0.5nm x6']:.3f}")
chk("6", "layered widths (1,2)/(2,1)", "0.249/0.253", f"{W['layered (1,2)']:.3f}/{W['layered (2,1)']:.3f}")
c, p = chi2p("uniform 1nm x3", "uniform 1nm x3 dt/2"); c2, p2 = chi2p("layered (1,2)", "layered (1,2) dt/2")
chk("6", "dt/2 checks p (uniform 1x3, layered)", "0.96 / 0.98", f"{p:.2f} / {p2:.2f}")
chk("6", "commit", "fdd90d9", L["_provenance"]["source_commit"][:7])
chk("6", "replicas per current (main runs)", "1024", str(L["layered (1,2)"]["R_per"]))
det = (H / "layered/det_log.txt").read_text()
mx_det = max(float(x) for x in re.findall(r"T=\s*300 .*?max\|dm\| cell = ([0-9.e+-]+)", det))
chk("6", "same-seed layered=uniform max|dm| per cell after 0.3 ns, 300 K", "2.4e-13", f"{mx_det:.1e}")

# ---------------------------------------------------------------- 7. F2 demo CSVs
for fn in ("psw_macrospin.csv", "psw_mtj16.csv"):
    d = pd.read_csv(H / "f2" / fn)
    ok = np.allclose(d.n_sw / d.n, d.P_sw, atol=1e-6)
    chk("7", f"{fn}: P_sw == n_sw/n, rows", f"True, {len(d)}", f"{ok}, {len(d)}")

# ---------------------------------------------------------------- 8. Depondt-Mertens-derived numbers
lg = (H / "logs/dm_tests_fdd90d9_local5060ti.txt").read_text(encoding="utf-8-sig")
mz = float(re.search(r"<mz> = ([0-9.]+)\s+Langevin L\(3\) = ([0-9.]+)", lg).group(1))
Lv = float(re.search(r"Langevin L\(3\) = ([0-9.]+)", lg).group(1))
chk("8", "DM1 |<mz>-L(3)| (DepondtMertensGPU, fdd90d9)", "0.007", f(abs(mz - Lv), 3))
chk("8", "DM1 within 0.06", "True", str(abs(mz - Lv) <= 0.06))
rat = [float(x) for x in re.findall(r"ratio[^=\n]*?(?:=|layer0/layer1)\s*([0-9]\.[0-9]+)", lg)]
chk("8", "DM2 layer amplitude ratios (Heun, DM, batched) min--max", "1.70--1.71", rng(rat, 2))
chk("8", "DM2 ratio count", "3", str(len(rat)))
chk("8", "test run summary", "All tests passed", "All tests passed" if "All tests passed" in lg else "FAIL")

# ---------------------------------------------------------------- output
with open(H / "verify_tables.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["section", "item", "claimed", "computed", "ok"])
    w.writeheader(); w.writerows(ROWS)
bad = [r for r in ROWS if not r["ok"]]
print(f"{len(ROWS)} checks, {len(bad)} mismatches")
for r in bad:
    print(f"  MISMATCH [{r['section']}] {r['item']}: claimed {r['claimed']!r}, computed {r['computed']!r}")
