"""Build tables (Markdown snippets) and the figure from results/*.json only.

  python make_report.py  ->  results/summary.json, results/tables.md,
                             batching_fair.png
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import os
RES = HERE / "results"
HOST = os.environ.get("HOST_TAG", "ubuntu94")
RES_T = RES / HOST          # timing data of one host; P_sw / stray data in RES
CASES = ["macro", "8", "16", "32", "64", "128"]
LABEL = {"macro": "macrospin (1 cell)", "8": "8×8 (40 nm)", "16": "16×16 (80 nm)",
         "32": "32×32 (160 nm)", "64": "64×64 (320 nm)", "128": "128×128 (640 nm)"}


def load(name):
    p = RES_T / name if (RES_T / name).exists() else RES / name
    d = json.loads(p.read_text()) if p.exists() else None
    # merge an extra-K "saturation" file (<name>_sat.json) into by_K
    ps = RES_T / name.replace(".json", "_sat.json")
    if d and ps.exists():
        s = json.loads(ps.read_text())
        for cs in s["cases"]:
            for c in d["cases"]:
                if c["case"] == cs["case"]:
                    c["by_K"].update(cs["by_K"])
    return d


def fmt(x, iq=None):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    s = f"{x:.3g}"
    if iq is not None and np.isfinite(iq):
        s += f" ±{iq / 2:.2g}"
    return s


def best_batched(d, case):
    """(best thr, R, iqr) and per-R dict for a batched result file."""
    if not d:
        return None, None, None, {}
    for c in d["cases"]:
        if c["case"] == case:
            byR = {int(R): v for R, v in c["by_R"].items() if "thr_rep_step_per_s" in v}
            if not byR:
                return None, None, None, {}
            R = max(byR, key=lambda r: byR[r]["thr_rep_step_per_s"])
            return byR[R]["thr_rep_step_per_s"], R, byR[R]["thr_iqr"], byR
    return None, None, None, {}


def best_conc(d, case):
    if not d:
        return None, None, None, {}
    for c in d["cases"]:
        if c["case"] == case:
            byK = {int(K): v for K, v in c["by_K"].items() if "thr_rep_step_per_s" in v
                   and np.isfinite(v["thr_rep_step_per_s"])}
            if not byK:
                return None, None, None, {}
            K = max(byK, key=lambda k: byK[k]["thr_rep_step_per_s"])
            return byK[K]["thr_rep_step_per_s"], K, byK[K]["thr_iqr"], byK
    return None, None, None, {}


def mx3_single(d, case):
    if not d:
        return None, None
    for c in d["cases"]:
        if c["case"] == case:
            return c["thr_rep_step_per_s"], c["thr_iqr"]
    return None, None


def mx3_tiled_best(d, case, gm):
    if not d:
        return None, None, None, {}
    rows = [c for c in d["cases"] if c["case"] == case and c["gap_over_size"] == gm
            and "thr_rep_step_per_s" in c]
    if not rows:
        return None, None, None, {}
    b = max(rows, key=lambda c: c["thr_rep_step_per_s"])
    return b["thr_rep_step_per_s"], b["R"], b["thr_iqr"], {c["R"]: c for c in rows}


def main():
    f64 = load("csd_batched_f64.json")
    f32 = load("csd_batched_f32.json")
    c64n, c64m = load("csd_conc_f64_nomps.json"), load("csd_conc_f64_mps.json")
    c32n, c32m = load("csd_conc_f32_nomps.json"), load("csd_conc_f32_mps.json")
    ms = load("mx3_single.json")
    mcn, mcm = load("mx3_conc_nomps.json"), load("mx3_conc_mps.json")
    mt = load("mx3_tiled.json")
    # mumax3 1-cell magnet (macrospin analogue) runs, merged into the 'macro' row
    for base, extra in ((ms, load("mx3_single_n1.json")), (mt, load("mx3_tiled_n1.json"))):
        if base and extra:
            for c in extra["cases"]:
                c = dict(c)
                c["case"] = "macro"
                base["cases"].append(c)

    summ = {"cases": {}}
    L = []
    L.append("| 격자 | CSD batched f64 (최적 R) | CSD 순차 R=1 f64 | CSD 동시 K (MPS 없음) | "
             "CSD 동시 K (MPS) | 배칭/최선 동시 (f64) | 배칭/순차 (f64) |")
    L.append("|---|---|---|---|---|---|---|")
    for case in CASES:
        b, R, biq, byR = best_batched(f64, case)
        seq = byR.get(1, {}).get("thr_rep_step_per_s")
        cn, Kn, cniq, _ = best_conc(c64n, case)
        cm, Km, cmiq, _ = best_conc(c64m, case)
        alts = [x for x in (seq, cn, cm) if x]
        best_alt = max(alts) if alts else None
        sp = b / best_alt if b and best_alt else None
        sps = b / seq if b and seq else None
        rec = {"batched_f64": b, "batched_f64_R": R, "seq_f64": seq,
               "conc_f64_nomps": cn, "conc_f64_nomps_K": Kn,
               "conc_f64_mps": cm, "conc_f64_mps_K": Km,
               "speedup_vs_best_csd_alt_f64": sp, "speedup_vs_seq_f64": sps,
               "batched_f64_byR": {R_: v["thr_rep_step_per_s"] for R_, v in byR.items()}}
        L.append(f"| {LABEL[case]} | {fmt(b, biq)} (R={R}) | {fmt(seq)} | {fmt(cn, cniq)} (K={Kn}) | "
                 f"{fmt(cm, cmiq)} (K={Km}) | **{fmt(sp)}×** | {fmt(sps)}× |")
        summ["cases"][case] = rec
    t1 = "\n".join(L)

    # float32 + mumax3 table
    L = []
    L.append("| 격자 | CSD batched f32 (최적 R) | CSD 동시 f32 최선 | mumax3 단일 | mumax3 동시 최선 | "
             "mumax3 타일 g=1× (최적 R) | mumax3 타일 g=3× (최적 R) | 배칭 f32 / 최선 대안(전체) | 최선 대안 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for case in CASES:
        b, R, biq, _ = best_batched(f32, case)
        cn, Kn, _, _ = best_conc(c32n, case)
        cm, Km, _, _ = best_conc(c32m, case)
        c32 = max([x for x in (cn, cm) if x], default=None)
        c32lab = ("MPS" if (cm or 0) >= (cn or 0) else "no MPS") + f", K={Km if (cm or 0) >= (cn or 0) else Kn}"
        s, siq = mx3_single(ms, case)
        mn, mKn, _, _ = best_conc(mcn, case)
        mm_, mKm, _, _ = best_conc(mcm, case)
        mconc = max([x for x in (mn, mm_) if x], default=None)
        t1x, R1, iq1, _ = mx3_tiled_best(mt, case, 1)
        t3x, R3, iq3, _ = mx3_tiled_best(mt, case, 3)
        # best alternative over everything that is not Claude-SD batching
        cand = {"CSD 동시 f32": c32, "CSD 동시 f64": max([x for x in (
                    summ["cases"][case]["conc_f64_nomps"], summ["cases"][case]["conc_f64_mps"],
                    summ["cases"][case]["seq_f64"]) if x], default=None),
                "mumax3 단일": s, "mumax3 동시": mconc,
                "mumax3 타일 g=1×": t1x, "mumax3 타일 g=3×": t3x}
        cand = {k: v for k, v in cand.items() if v}
        bk = max(cand, key=cand.get) if cand else None
        sp = b / cand[bk] if b and bk else None
        # crosstalk-free alternatives only (exclude g=1x tiling)
        cand_nx = {k: v for k, v in cand.items() if k != "mumax3 타일 g=1×"}
        bk_nx = max(cand_nx, key=cand_nx.get) if cand_nx else None
        summ["cases"][case].update({
            "batched_f32": b, "batched_f32_R": R, "conc_f32_best": c32,
            "mx3_single": s, "mx3_conc_best": mconc, "mx3_tiled_g1": t1x, "mx3_tiled_g1_R": R1,
            "mx3_tiled_g3": t3x, "mx3_tiled_g3_R": R3,
            "best_alt_all": bk, "best_alt_all_thr": cand.get(bk) if bk else None,
            "speedup_f32_vs_best_alt_all": sp,
            "best_alt_no_g1": bk_nx,
            "speedup_f32_vs_best_alt_no_g1": (b / cand_nx[bk_nx]) if b and bk_nx else None,
            "speedup_f64_vs_best_alt_all": (summ["cases"][case]["batched_f64"] / cand[bk])
            if summ["cases"][case]["batched_f64"] and bk else None})
        L.append(f"| {LABEL[case]} | {fmt(b, biq)} (R={R}) | {fmt(c32)} ({c32lab}) | {fmt(s, siq)} | "
                 f"{fmt(mconc)} | {fmt(t1x, iq1)} (R={R1}) | {fmt(t3x, iq3)} (R={R3}) | "
                 f"**{fmt(sp)}×** | {bk} |")
    t2 = "\n".join(L)

    # concurrency scaling detail
    L = ["| 격자 | 방식 | " + " | ".join(f"K={k}" for k in (1, 2, 4, 8, 16, 24, 32)) + " |",
         "|---|---|" + "---|" * 7]
    for case in CASES:
        for lab, d in (("CSD f64 MPS 없음", c64n), ("CSD f64 MPS", c64m),
                       ("CSD f32 MPS 없음", c32n), ("CSD f32 MPS", c32m),
                       ("mumax3 MPS 없음", mcn), ("mumax3 MPS", mcm)):
            _, _, _, byK = best_conc(d, case)
            errs = {}
            if d:
                for c in d["cases"]:
                    if c["case"] == case:
                        errs = {int(K): v for K, v in c["by_K"].items() if "error" in v}
            if not byK and not errs:
                continue
            cells = []
            for k in (1, 2, 4, 8, 16, 24, 32):
                if k in byK:
                    cells.append(fmt(byK[k]["thr_rep_step_per_s"]))
                elif k in errs:
                    cells.append("실패")
                else:
                    cells.append("")
            L.append(f"| {LABEL[case]} | {lab} | " + " | ".join(cells) + " |")
    t3 = "\n".join(L)

    # batched R scan
    L = ["| 격자 | 정밀도 | " + " | ".join(f"R={r}" for r in (1, 16, 64, 256, 1024)) + " |",
         "|---|---|" + "---|" * 5]
    for case in CASES:
        for lab, d in (("f64", f64), ("f32", f32)):
            if not d:
                continue
            for c in d["cases"]:
                if c["case"] == case:
                    cells = []
                    for r in (1, 16, 64, 256, 1024):
                        v = c["by_R"].get(str(r), {})
                        cells.append(fmt(v.get("thr_rep_step_per_s")) if "thr_rep_step_per_s" in v
                                     else ("실패(메모리)" if "error" in v else ""))
                    L.append(f"| {LABEL[case]} | {lab} | " + " | ".join(cells) + " |")
    t4 = "\n".join(L)

    # tiled detail
    L = ["| 자석 | gap | R | 격자 | 처리량 (rep·step/s) |", "|---|---|---|---|---|"]
    if mt:
        for c in mt["cases"]:
            v = (fmt(c["thr_rep_step_per_s"], c["thr_iqr"]) if "thr_rep_step_per_s" in c
                 else ("건너뜀 (" + c["skipped"] + ")" if "skipped" in c else "실패"))
            L.append(f"| {c['case']}×{c['case']} | {c['gap_over_size']}× ({c['gap_cells']} 셀) | {c['R']} | "
                     f"{c['grid_side']}² | {v} |")
    t5 = "\n".join(L)

    # P_sw table
    psw = {}
    for name, lab in (("csd_batched", "Claude-SD batched (R=768, 한 번 실행)"),
                      ("csd_singles", "Claude-SD R=1 단일 실행 768회 (8 프로세스)"),
                      ("mx3_singles_N96", "mumax3 고립 단일 실행 (J당 96회)"),
                      ("mx3_tiled_g112_R64", "mumax3 타일 gap=7× (R=64, 사실상 고립)"),
                      ("mx3_tiled_g48_R256", "mumax3 타일 gap=3× (R=256)"),
                      ("mx3_tiled_g16_R256", "mumax3 타일 gap=1× (R=256)")):
        d = load(f"psw_{name}.json")
        if d:
            psw[lab] = {J: (v["P_sw"], v["se"], v["n"]) for J, v in d["by_J"].items()}
    Js = sorted({J for v in psw.values() for J in v}, key=float)
    L = ["| 방법 | " + " | ".join(f"J={float(J)/1e11:.1f}e11" for J in Js) + " |",
         "|---|" + "---|" * len(Js)]
    for lab, v in psw.items():
        L.append(f"| {lab} | " + " | ".join(
            (f"{v[J][0]:.3f} ± {v[J][1]:.3f} (N={v[J][2]})" if J in v else "") for J in Js) + " |")
    t6 = "\n".join(L)

    # z-scores between pairs
    def z(a, b, J):
        pa, sa, _ = psw[a][J]
        pb, sb, _ = psw[b][J]
        return (pa - pb) / np.sqrt(sa ** 2 + sb ** 2 + 1e-12)
    keys = list(psw)
    zrows = []
    pairs = [(0, 1), (2, 3), (4, 3), (5, 3), (4, 2), (5, 2), (0, 2)]
    for i, j in pairs:
        if i < len(keys) and j < len(keys):
            a, b = keys[i], keys[j]
            zs = [z(a, b, J) for J in Js if J in psw[a] and J in psw[b]]
            zrows.append(f"| {a} − {b} | " + " | ".join(f"{x:+.2f}" for x in zs) + " |")
    t7 = "\n".join(["| 비교 (차이/합성 표준오차) | " + " | ".join(f"J={float(J)/1e11:.1f}e11" for J in Js) + " |",
                    "|---|" + "---|" * len(Js)] + zrows)
    summ["psw"] = {k: {J: list(v) for J, v in vv.items()} for k, vv in psw.items()}

    stray = load("stray_field.json")
    L = ["| 자석 | gap | 최근접 8개 H_z (A/m) | 15×15 격자 H_z (A/m) | H_K,eff 대비 |", "|---|---|---|---|---|"]
    if stray:
        for c in stray["cases"]:
            L.append(f"| {c['n']}×{c['n']} | {c['gap_over_size']}× | {c['nn8']['Hz_mean_A_per_m']:.0f} | "
                     f"{c['lattice']['Hz_mean_A_per_m']:.0f} | {c['ratio_lattice_to_HK']*100:.3f} % |")
    t8 = "\n".join(L)

    # headline: f64 batching (the manuscript's configuration) vs best alternatives
    L = ["| 격자 | CSD batched f64 (최적 R) | 최선 독립 프로세스 대안 | 배칭 배율 | "
         "최선 대안 (타일 포함) | 배칭 배율 | 판정 (<2×?) |", "|---|---|---|---|---|---|---|"]
    for case in CASES:
        r = summ["cases"][case]
        indep = {"CSD 순차 R=1": r.get("seq_f64"),
                 "CSD K 프로세스 (MPS 없음)": r.get("conc_f64_nomps"),
                 "CSD K 프로세스 + MPS": r.get("conc_f64_mps"),
                 "CSD f32 K 프로세스": r.get("conc_f32_best"),
                 "mumax3 단일": r.get("mx3_single"), "mumax3 K 프로세스": r.get("mx3_conc_best")}
        indep = {k: v for k, v in indep.items() if v}
        allalt = dict(indep)
        if r.get("mx3_tiled_g1"):
            allalt["mumax3 타일 gap=1×"] = r["mx3_tiled_g1"]
        if r.get("mx3_tiled_g3"):
            allalt["mumax3 타일 gap=3×"] = r["mx3_tiled_g3"]
        b = r.get("batched_f64")
        ki = max(indep, key=indep.get) if indep else None
        ka = max(allalt, key=allalt.get) if allalt else None
        si = b / indep[ki] if b and ki else None
        sa = b / allalt[ka] if b and ka else None
        r.update(best_indep=ki, best_indep_thr=indep.get(ki) if ki else None, speedup_f64_vs_indep=si,
                 best_all=ka, best_all_thr=allalt.get(ka) if ka else None, speedup_f64_vs_all=sa)
        verdict = "–" if si is None else ("**< 2×**" if min(si, sa or si) < 2 else "≥ 2×")
        L.append(f"| {LABEL[case]} | {fmt(b)} (R={r.get('batched_f64_R')}) | {ki}: {fmt(indep.get(ki))} | "
                 f"**{fmt(si)}×** | {ka}: {fmt(allalt.get(ka))} | **{fmt(sa)}×** | {verdict} |")
    t0 = "\n".join(L)

    (RES_T / "tables.md").write_text("\n\n".join(
        ["## T0 headline", t0, "## T1 f64", t1, "## T2 f32 + mumax3", t2, "## T3 concurrency", t3,
         "## T4 batched R scan", t4, "## T5 tiled", t5, "## T6 P_sw", t6, "## T7 z", t7,
         "## T8 stray", t8]), encoding="utf-8")
    (RES_T / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print((RES_T / "tables.md").read_text(encoding="utf-8"))
    figure(summ, f64, f32, c64n, c64m, ms, mcn, mcm, mt, psw, Js)


def figure(summ, f64, f32, c64n, c64m, ms, mcn, mcm, mt, psw, Js):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 10,
                         "legend.fontsize": 7})
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 3.9))
    xs = [1, 64, 256, 1024, 4096, 16384]
    x = np.array(xs, float)

    def series(key):
        return np.array([summ["cases"][c].get(key) or np.nan for c in CASES], float)

    a = ax[0]
    sty = [("batched_f64", "CSD batched f64", "C0", "o-"),
           ("batched_f32", "CSD batched f32", "C0", "o--"),
           ("seq_f64", "CSD R=1 sequential f64", "0.4", "s:"),
           ("conc_f64_nomps", "CSD K procs f64", "C1", "^-"),
           ("conc_f64_mps", "CSD K procs + MPS f64", "C1", "v--"),
           ("mx3_conc_best", "mumax3 K procs (best)", "C2", "d-"),
           ("mx3_tiled_g1", "mumax3 tiled gap 1×", "C3", "x-"),
           ("mx3_tiled_g3", "mumax3 tiled gap 3×", "C3", "+--")]
    for key, lab, col, ls in sty:
        y = series(key)
        if np.isfinite(y).any():
            m = np.isfinite(y)
            a.plot(x[m], y[m], ls, color=col, label=lab, ms=3.5, lw=1)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("cells per replica"); a.set_ylabel("replica·steps / s")
    a.set_title("(a) best throughput per method")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6)
    a.grid(alpha=0.3, which="both", lw=0.4)

    a = ax[1]
    for key, lab, col, ls in (("speedup_vs_seq_f64", "vs R=1 sequential (paper)", "0.4", "s:"),
                              ("speedup_f64_vs_indep", "vs best independent processes", "C1", "^-"),
                              ("speedup_f64_vs_all", "vs best incl. mumax3 tiling", "C3", "o-")):
        y = series(key)
        m = np.isfinite(y)
        if m.any():
            a.plot(x[m], y[m], ls, color=col, label=lab, ms=3.5, lw=1)
    a.axhline(2, color="k", lw=0.8, ls="--")
    a.text(1.2, 2.15, "2× threshold", fontsize=7)
    a.axhline(1, color="k", lw=0.5)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("cells per replica"); a.set_ylabel("speed-up of batching")
    a.set_title("(b) batching speed-up")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=6)
    a.grid(alpha=0.3, which="both", lw=0.4)

    a = ax[2]
    labs = list(psw)
    w = 0.8 / max(1, len(labs))
    short = ["CSD batched", "CSD R=1 ×768", "mx3 isolated", "mx3 gap 7×", "mx3 gap 3×", "mx3 gap 1×"]
    for i, lab in enumerate(labs):
        p = [psw[lab].get(J, (np.nan, np.nan, 0))[0] for J in Js]
        e = [psw[lab].get(J, (np.nan, np.nan, 0))[1] for J in Js]
        a.bar(np.arange(len(Js)) + (i - (len(labs) - 1) / 2) * w, p, w, yerr=e,
              label=short[i] if i < len(short) else lab, capsize=1.5,
              error_kw={"lw": 0.6})
    a.set_xticks(range(len(Js)))
    a.set_xticklabels([f"{float(J)/1e11:.1f}" for J in Js])
    a.set_xlabel(r"$J$ ($10^{11}$ A m$^{-2}$), 16×16")
    a.set_ylabel(r"$P_\mathrm{sw}$(2 ns)")
    a.set_title("(c) correctness / crosstalk")
    a.set_ylim(0, 1.0)
    a.legend(frameon=False, ncol=2, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(HERE / f"batching_fair_{HOST}.png", dpi=300)
    print("wrote", HERE / f"batching_fair_{HOST}.png")


if __name__ == "__main__":
    main()
