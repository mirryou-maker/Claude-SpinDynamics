"""Tables for the f32-batched-demag re-benchmark.

  python make_f32_report.py            # writes results_f32/<host>/tables_f32.md for each host dir

Reads results_f32/<host>/{csd_batched_f32,csd_batched_f64,csd_conc_f32_mps,
csd_conc_f64_mps,mx3_tiled_g1,mx3_tiled_g1_n1}.json (same JSON schema as
../results/<host>/) and the pre-fix f32 batched numbers from
../results/<host>/csd_batched_f32.json when present (ubuntu94 only).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "results"
CASES = ["macro", "8", "16", "32", "64"]
LABEL = {"macro": "macrospin", "8": "8×8", "16": "16×16", "32": "32×32", "64": "64×64"}


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def best_batched(d, case):
    if not d:
        return None, None
    for c in d["cases"]:
        if c["case"] == case:
            best = max(((v["thr_rep_step_per_s"], int(R)) for R, v in c["by_R"].items()
                        if "thr_rep_step_per_s" in v), default=(None, None))
            return best
    return None, None


def by_R(d, case):
    if not d:
        return {}
    for c in d["cases"]:
        if c["case"] == case:
            return {int(R): v.get("thr_rep_step_per_s") for R, v in c["by_R"].items()}
    return {}


def best_conc(d, case):
    if not d:
        return None, None
    for c in d["cases"]:
        if c["case"] == case:
            return max(((v["thr_rep_step_per_s"], int(K)) for K, v in c["by_K"].items()
                        if "thr_rep_step_per_s" in v), default=(None, None))
    return None, None


def best_tiled(ds, case):
    n = "1" if case == "macro" else case
    best = (None, None)
    for d in ds:
        if not d:
            continue
        for c in d["cases"]:
            if c["case"] == n and c.get("gap_over_size") == 1 and "thr_rep_step_per_s" in c:
                if best[0] is None or c["thr_rep_step_per_s"] > best[0]:
                    best = (c["thr_rep_step_per_s"], c["R"])
    return best


def f(x):
    return "–" if x is None else f"{x:.3g}"


def report(hd):
    g = lambda n: load(hd / f"{n}.json")
    b32, b64 = g("csd_batched_f32"), g("csd_batched_f64")
    c32, c64 = g("csd_conc_f32_mps"), g("csd_conc_f64_mps")
    tiles = [g("mx3_tiled_g1"), g("mx3_tiled_g1_n1")]
    old32 = load(OLD / hd.name / "csd_batched_f32.json")
    old64 = load(OLD / hd.name / "csd_batched_f64.json")
    out = [f"# f32 batched demag re-benchmark — {hd.name}", ""]
    out += ["## T1 batched f32 (fixed) vs alternatives (rep·step/s, best R / best K)", "",
            "| grid | CSD batched f32 | CSD batched f64 | f32/f64 | mumax3 tiled gap 1× | CSD R=1 ×K + MPS (best of f32,f64) "
            "| **f32 batched / tiled** | f64 batched / tiled | **f32 batched / MPS** | summary |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for case in CASES:
        t32, r32 = best_batched(b32, case)
        t64, r64 = best_batched(b64, case)
        tt, rt = best_tiled(tiles, case)
        m32, k32 = best_conc(c32, case)
        m64, k64 = best_conc(c64, case)
        cand = [(m, k, "f32") for m, k in [(m32, k32)] if m] + [(m, k, "f64") for m, k in [(m64, k64)] if m]
        mb = max(cand) if cand else (None, None, None)
        rt32 = t32 / tt if t32 and tt else None
        rt64 = t64 / tt if t64 and tt else None
        rm32 = t32 / mb[0] if t32 and mb[0] else None
        worst = min(x for x in (rt32, rm32) if x is not None) if (rt32 or rm32) else None
        verdict = "–" if worst is None else (f"{worst:.2f}× vs best alt: " + ("<2×" if worst < 2 else ">=2×"))
        out.append(f"| {LABEL[case]} | {f(t32)} (R={r32}) | {f(t64)} (R={r64}) | "
                   f"{f(t32 / t64 if t32 and t64 else None)} | {f(tt)} (R={rt}) | "
                   f"{f(mb[0])} ({mb[2]}, K={mb[1]}) | **{f(rt32)}×** | {f(rt64)}× | **{f(rm32)}×** | {verdict} |")
        summ[case] = dict(batched_f32=t32, R_f32=r32, batched_f64=t64, R_f64=r64, tiled_g1=tt,
                          R_tiled=rt, mps_best=mb[0], mps_K=mb[1], mps_prec=mb[2],
                          ratio_f32_tiled=rt32, ratio_f64_tiled=rt64, ratio_f32_mps=rm32,
                          ratio_f32_best_alt=worst)
    out += ["", "## T2 batched R scan (this run, and pre-fix run from ../results/ if present)", "",
            "| grid | build | R=1 | R=64 | R=256 | R=1024 |", "|---|---|---|---|---|---|"]
    for case in CASES:
        for name, d in [("f32 fixed", b32), ("f64", b64), ("f32 pre-fix (old run)", old32),
                        ("f64 (old run)", old64)]:
            br = by_R(d, case)
            if br:
                out.append(f"| {LABEL[case]} | {name} | " + " | ".join(f(br.get(R)) for R in (1, 64, 256, 1024)) + " |")
    out += ["", "## T3 concurrent R=1 + MPS (rep·step/s)", "",
            "| grid | build | K=1 | K=2 | K=4 | K=8 | K=16 |", "|---|---|---|---|---|---|---|"]
    for case in CASES:
        for name, d in [("f32", c32), ("f64", c64)]:
            if not d:
                continue
            for c in d["cases"]:
                if c["case"] == case:
                    out.append(f"| {LABEL[case]} | {name} | " + " | ".join(
                        f(c["by_K"].get(str(K), {}).get("thr_rep_step_per_s")) for K in (1, 2, 4, 8, 16)) + " |")
    (hd / "tables_f32.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    (hd / "summary_f32.json").write_text(json.dumps(summ, indent=1))
    print("\n".join(out))


if __name__ == "__main__":
    for hd in sorted(p for p in HERE.iterdir() if p.is_dir() and p.name.startswith("ubuntu")
                     and (p / "csd_batched_f32.json").exists()):
        report(hd)
