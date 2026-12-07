"""NB32 mesh study (Supplementary Section S10): collect out/mesh/*.json ->
mesh_psw.csv, mesh_t0.csv, mesh_summary.csv/.json (rows "new n=.. dt=.." and the
independent-seed repeat "repeat_s2 .."), and mtj_mesh_cache_regen.json (schema of
paper/showcase/figure/mtj_mesh_cache.json, read by make_mtj_mesh.py). The T=0
64x64 3-ns record is read from benchmarks/stt_regen_20261201/out/mesh (T=0 runs
use no noise). Comparison rows against records of other builds and
mesh_point_compare.csv are written to ../philox_stride_erratum/; they are
computed in the same order as before so the bootstrap draws of every row are
unchanged.

J50 estimators:
  probit : MLE of P = Phi((J - mu)/s) on the binomial counts; 95 % CI from a
           parametric bootstrap (2000 resamples of n_sw ~ Bin(N, p_fit)) and
           a profile-likelihood interval for mu.
  linear : linear interpolation between the bracketing sweep points (the
           manuscript's estimator); 95 % CI from a parametric bootstrap of the
           observed counts (n_sw ~ Bin(N, p_obs)), as in SI S10.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, chi2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / "out" / "mesh"
PRE = HERE.parent / "stt_regen_20261201" / "out" / "mesh"
ERR = HERE.parent / "philox_stride_erratum"
rng = np.random.default_rng(20261201)


def nll(theta, J, k, N):
    mu, ls = theta
    p = norm.cdf((J - mu) / np.exp(ls))
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.sum(k * np.log(p) + (N - k) * np.log(1 - p))


def probit(J, k, N, start=None):
    J = np.asarray(J, float) / 1e12; k = np.asarray(k, float); N = np.asarray(N, float)
    p = k / N
    mu0 = J[np.argmin(np.abs(p - 0.5))]
    best = None
    starts = [(mu0, s0) for s0 in (0.002, 0.005, 0.01, 0.02)] if start is None else [start]
    for mu0, s0 in starts:
        r = minimize(nll, [mu0, np.log(s0)], args=(J, k, N), method="Nelder-Mead",
                     options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    return best.x[0], np.exp(best.x[1]), best.fun


def probit_ci(J, k, N, nboot=2000):
    mu, s, f = probit(J, k, N)
    Jn = np.asarray(J) / 1e12
    pf = norm.cdf((Jn - mu) / s)
    bs = []
    for _ in range(nboot):
        kk = rng.binomial(np.asarray(N, int), pf)
        bs.append(probit(J, kk, N, start=(mu, s))[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # profile likelihood for mu
    def prof(m):
        r = minimize(lambda ls: nll([m, ls[0]], Jn, np.asarray(k, float), np.asarray(N, float)),
                     [np.log(s)], method="Nelder-Mead")
        return r.fun
    grid = np.linspace(mu - 6 * s, mu + 6 * s, 241)
    pl = np.array([prof(m) for m in grid]) - f
    inside = grid[pl <= chi2.ppf(0.95, 1) / 2]
    return dict(mu=mu, sigma=s, boot_lo=lo, boot_hi=hi,
                prof_lo=float(inside.min()), prof_hi=float(inside.max()))


def lin50(J, P):
    J = np.asarray(J, float); P = np.asarray(P, float)
    for a in range(len(J) - 1):
        if (P[a] - 0.5) * (P[a + 1] - 0.5) <= 0 and P[a] != P[a + 1]:
            return J[a] + (0.5 - P[a]) * (J[a + 1] - J[a]) / (P[a + 1] - P[a])
    return np.nan


def lin50_ci(J, k, N, nboot=2000):
    k = np.asarray(k); N = np.asarray(N)
    est = lin50(J, k / N)
    bs = [lin50(J, rng.binomial(N, k / N) / N) for _ in range(nboot)]
    bs = np.array(bs); bs = bs[np.isfinite(bs)]
    if len(bs) < 0.9 * nboot:
        return est, np.nan, np.nan
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def summarize(label, J, k, N):
    J = np.asarray(J, float); k = np.asarray(k, int); N = np.asarray(N, int)
    pc = probit_ci(J, k, N)
    l, llo, lhi = lin50_ci(J, k, N)
    return dict(label=label, n_points=len(J), N_per_point=int(np.median(N)),
                J50_probit=pc["mu"], ci_boot=[pc["boot_lo"], pc["boot_hi"]],
                ci_prof=[pc["prof_lo"], pc["prof_hi"]], width_sigma=pc["sigma"],
                J50_linear=l / 1e12, ci_linear=[llo / 1e12, lhi / 1e12])


def main():
    recs = [json.loads(p.read_text()) for p in sorted(OUT.glob("sweep_*.json"))]
    t0s = [json.loads(p.read_text()) for p in sorted(OUT.glob("t0_*.json"))]
    have = {(r["mesh"], r["dt"], r["t_window"]) for r in t0s}
    for p in sorted(PRE.glob("t0_*.json")):
        r = json.loads(p.read_text())
        if (r["mesh"], r["dt"], r["t_window"]) not in have and r["mesh"] == 64:
            r["reused_from"] = str(p.relative_to(HERE.parent)); t0s.append(r)
    pre = [json.loads(p.read_text()) for p in sorted(PRE.glob("sweep_*.json"))]
    with open(HERE / "mesh_psw.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mesh_n", "cell_nm", "dt_s", "dt_rule_s", "J_A_per_m2", "n_switched",
                    "N_trials", "P_sw", "seed", "n_steps", "wall_s", "host", "gpu",
                    "source_commit", "micromag_version", "run_tag"])
        for r in sorted(recs, key=lambda r: (r["mesh"], -r["dt"], r["J"])):
            pv = r["provenance"]
            w.writerow([r["mesh"], round(r["dxy"] * 1e9, 3), r["dt"], r["dt_rule"], r["J"],
                        r["n_sw"], r["N"], r["P_sw"], r["seed"], r["n_steps"],
                        round(r["wall_s"], 1), pv["host"], pv["gpu"], pv["source_commit"],
                        pv["micromag_version"], r.get("run_tag", "")])
    with open(HERE / "mesh_t0.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mesh_n", "cell_nm", "dt_s", "t_window_s", "J_threshold_A_per_m2",
                    "nonmonotone_coarse_above", "wall_s", "host", "source_commit"])
        for r in sorted(t0s, key=lambda r: (r["mesh"], r["t_window"], -r["dt"])):
            w.writerow([r["mesh"], round(r["dxy"] * 1e9, 3), r["dt"], r["t_window"],
                        r["J_threshold"], r["nonmonotone_coarse_above"], round(r["wall_s"], 1),
                        r["provenance"]["host"], r["provenance"]["source_commit"]])

    groups = {}
    for r in recs:
        if r.get("run_tag"):          # cross-host repeat, reported separately
            continue
        groups.setdefault((r["mesh"], r["dt"]), []).append(r)
    summ = []
    for (n, dt), rs in sorted(groups.items(), key=lambda x: (x[0][0], -x[0][1])):
        rs = sorted(rs, key=lambda r: r["J"])
        J = [r["J"] for r in rs]; k = [r["n_sw"] for r in rs]; N = [r["N"] for r in rs]
        if len(rs) < 3 or not (0 < sum(k) < sum(N)):
            continue
        s = summarize(f"new n={n} dt={dt:.3e}", J, k, N)
        s.update(mesh=n, dt=dt, is_rule=abs(dt - rs[0]["dt_rule"]) < 1e-20,
                 wall_s=sum(r["wall_s"] for r in rs),
                 J_min=min(J) / 1e12, J_max=max(J) / 1e12)
        summ.append(s)

    # pre-fix regeneration (36b9c95) through the same estimators
    pgroups = {}
    for r in pre:
        if r.get("run_tag"):
            continue
        pgroups.setdefault((r["mesh"], r["dt"]), []).append(r)
    old = []
    for (n, dt), rs in sorted(pgroups.items(), key=lambda x: (x[0][0], -x[0][1])):
        rs = sorted(rs, key=lambda r: r["J"])
        J = [r["J"] for r in rs]; k = [r["n_sw"] for r in rs]; N = [r["N"] for r in rs]
        if len(rs) < 3 or not (0 < sum(k) < sum(N)):
            continue
        s_ = summarize(f"prefix(36b9c95) n={n} dt={dt:.3e}", J, k, N)
        s_.update(mesh=n, dt=dt, source="stt_regen_20261201/out/mesh")
        old.append(s_)
    # per-point comparison new vs prefix (same J, dt, seed; different Philox streams)
    pidx = {(r["mesh"], r["dt"], round(r["J"] / 1e9), r.get("run_tag", "")): r for r in pre}
    with open(ERR / "mesh_point_compare.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mesh_n", "dt_s", "J_e12", "seed", "new_k", "new_N", "new_P",
                    "prefix_k", "prefix_N", "prefix_P", "z_two_prop"])
        for r in sorted(recs, key=lambda r: (r["mesh"], -r["dt"], r["J"])):
            q = pidx.get((r["mesh"], r["dt"], round(r["J"] / 1e9), r.get("run_tag", "")))
            if q is None:
                continue
            p1, p2 = r["n_sw"] / r["N"], q["n_sw"] / q["N"]
            pp = (r["n_sw"] + q["n_sw"]) / (r["N"] + q["N"])
            se = np.sqrt(max(pp * (1 - pp), 1e-12) * (1 / r["N"] + 1 / q["N"]))
            w.writerow([r["mesh"], r["dt"], r["J"] / 1e12, r["seed"], r["n_sw"], r["N"],
                        round(p1, 4), q["n_sw"], q["N"], round(p2, 4), round((p1 - p2) / se, 2)])

    # manuscript data through the same estimators
    cache = json.loads((ROOT / "paper/showcase/figure/mtj_mesh_cache.json").read_text())
    for key, r in cache.items():
        k = np.round(np.array(r["P"]) * r["N"]).astype(int)
        s = summarize(f"old SI/Fig.S10 cache n={key} dt={r['dt']:.3e}", r["J"], k, [r["N"]] * len(k))
        s.update(mesh=int(key), dt=r["dt"], source="paper/showcase/figure/mtj_mesh_cache.json")
        old.append(s)
    d32 = {}
    with open(ROOT / "notebooks/32d_psw_fine.csv") as fh:
        for row in csv.DictReader(fh):
            d32.setdefault(int(row["mesh_n"]), []).append(row)
    for n, rows in sorted(d32.items()):
        J = [float(x["J_A_per_m2"]) for x in rows]; k = [int(x["n_switched"]) for x in rows]
        N = [int(x["N_trials"]) for x in rows]
        s = summarize(f"old NB32d n={n} dt={float(rows[0]['dt_s']):.3e}", J, k, N)
        s.update(mesh=n, dt=float(rows[0]["dt_s"]), source="notebooks/32d_psw_fine.csv")
        old.append(s)

    # independent-seed repeats (run_tag, e.g. "_s2" = SEED_OFFSET 500000, 2026-12-04),
    # same estimators; computed after the rows above so their bootstrap draws are unchanged
    rgroups = {}
    for r in recs:
        if r.get("run_tag"):
            rgroups.setdefault((r["mesh"], r["dt"], r["run_tag"]), []).append(r)
    rep = []
    for (n, dt, tag), rs in sorted(rgroups.items(), key=lambda x: (x[0][0], x[0][2], -x[0][1])):
        rs = sorted(rs, key=lambda r: r["J"])
        J = [r["J"] for r in rs]; k = [r["n_sw"] for r in rs]; N = [r["N"] for r in rs]
        if len(rs) < 3 or not (0 < sum(k) < sum(N)):
            continue
        s = summarize(f"repeat{tag} n={n} dt={dt:.3e}", J, k, N)
        s.update(mesh=n, dt=dt, run_tag=tag, seeds=[r["seed"] for r in rs],
                 is_rule=abs(dt - rs[0]["dt_rule"]) < 1e-20)
        rep.append(s)
    old = old + rep

    def write_summary(folder, rows, payload):
        (folder / "mesh_summary.json").write_text(json.dumps(payload, indent=1))
        with open(folder / "mesh_summary.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["label", "mesh_n", "dt_s", "N_per_point", "n_points", "J50_probit_e12",
                        "ci95_boot_lo", "ci95_boot_hi", "ci95_prof_lo", "ci95_prof_hi",
                        "probit_sigma_e12", "J50_linear_e12", "ci95_lin_lo", "ci95_lin_hi"])
            for s in rows:
                w.writerow([s["label"], s["mesh"], s["dt"], s["N_per_point"], s["n_points"],
                            f"{s['J50_probit']:.5f}", f"{s['ci_boot'][0]:.5f}", f"{s['ci_boot'][1]:.5f}",
                            f"{s['ci_prof'][0]:.5f}", f"{s['ci_prof'][1]:.5f}", f"{s['width_sigma']:.5f}",
                            f"{s['J50_linear']:.5f}", f"{s['ci_linear'][0]:.5f}", f"{s['ci_linear'][1]:.5f}"])

    write_summary(HERE, summ + rep, dict(new=summ, repeat=rep))
    write_summary(ERR, summ + old, dict(new=summ, old=old[:len(old) - len(rep)], repeat=rep))
    for s in summ + old:
        print(f"{s['label']:<52} N={s['N_per_point']:>4}  probit {s['J50_probit']:.4f} "
              f"[{s['ci_boot'][0]:.4f},{s['ci_boot'][1]:.4f}]  linear {s['J50_linear']:.4f} "
              f"[{s['ci_linear'][0]:.4f},{s['ci_linear'][1]:.4f}]")

    # cache in the manuscript schema (dt-rule runs only) for make_mtj_mesh.py
    t0rule = {r["mesh"]: r["J_threshold"] for r in t0s
              if abs(r["t_window"] - 3e-9) < 1e-15 and abs(r["dt"] - min(2e-13, 5e-14 * (r["dxy"] / 2.5e-9) ** 2)) < 1e-20}
    cache_new = {}
    for (n, dt), rs in groups.items():
        if abs(dt - rs[0]["dt_rule"]) > 1e-20:
            continue
        rs = sorted(rs, key=lambda r: r["J"])
        cache_new[str(n)] = dict(dxy=rs[0]["dxy"], Jc0=t0rule.get(n, float("nan")), dt=dt,
                                 N=rs[0]["N"], J=[r["J"] for r in rs], P=[r["P_sw"] for r in rs])
    (HERE / "mtj_mesh_cache_regen.json").write_text(json.dumps(cache_new))


if __name__ == "__main__":
    main()
