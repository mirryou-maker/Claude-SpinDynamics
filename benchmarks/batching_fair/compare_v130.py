"""Table S10 (replica batching) from the v1.3.0 re-time, next to the 2026-12-01 campaigns.

  python compare_v130.py ubuntu94 [ubuntu98]   -> results_v130/<host>/table_s10.json and a printed comparison

v1.3.0 data: results_v130/<host>/results/*.json (one session, K = 1..32 in both precisions).
"""
import json, math, sys
from pathlib import Path
H = Path(__file__).resolve().parent
CASES = ["macro", "8", "16", "32", "64", "128"]
KEY = "thr_rep_step_per_s"


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def table(d, case, by):
    for c in (d or {"cases": []})["cases"]:
        if c["case"] == case:
            return {int(k): v[KEY] for k, v in c.get(by, {}).items() if math.isfinite(v.get(KEY, math.nan))}
    return {}


def best(t):
    return max(((v, k) for k, v in t.items()), default=(None, None))


def trunc3(x):
    """three significant figures, truncated (never rounded up), as in the SI table"""
    if x is None:
        return None
    e = math.floor(math.log10(abs(x))) - 2
    return math.floor(x / 10**e + 1e-9) * 10**e


def rows(d):
    g = lambda n: load(d / f"{n}.json")
    b = {"f32": g("csd_batched_f32"), "f64": g("csd_batched_f64")}
    conc = {(p, m): g(f"csd_conc_{p}_{m}") for p in ("f32", "f64") for m in ("mps", "nomps")}
    tiles = [x for x in (g("mx3_tiled"), g("mx3_tiled_n1"), g("mx3_tiled_g1"), g("mx3_tiled_g1_n1")) if x]
    single, mconc = g("mx3_single"), g("mx3_conc_mps")
    out = {}
    for case in CASES:
        r = {}
        for p in ("f32", "f64"):
            t = table(b[p], case, "by_R")
            r[f"batched_{p}"], r[f"batched_{p}_R"] = best(t)
            r[f"seq_{p}"] = t.get(1)
            for m in ("mps", "nomps"):
                t = table(conc[p, m], case, "by_K")
                r[f"conc_{p}_{m}"], r[f"conc_{p}_{m}_K"] = best(t)
                r[f"conc_{p}_{m}_Kmax"] = max(t, default=None)
                r[f"conc_{p}_{m}_K1"] = t.get(1)
        n = "1" if case == "macro" else case
        for gap in (1, 3):
            r[f"tiled_g{gap}"], r[f"tiled_g{gap}_R"] = max(
                ((c[KEY], c["R"]) for x in tiles for c in x["cases"]
                 if c["case"] == n and c.get("gap_over_size") == gap and KEY in c), default=(None, None))
        r["mx3_single"] = next((c[KEY] for c in (single or {"cases": []})["cases"] if c["case"] == case), None)
        r["mx3_conc"], r["mx3_conc_K"] = best(table(mconc, case, "by_K"))
        cb = max(((r[f"conc_{p}_mps"] or 0, p) for p in ("f32", "f64")))
        r["conc_best"], r["conc_best_prec"] = (cb[0] or None), cb[1]
        div = lambda a, c: a / c if a and c else None
        r["f32_over_conc"] = div(r["batched_f32"], r["conc_best"])
        r["f32_over_tiled"] = div(r["batched_f32"], r["tiled_g1"])
        r["f64_over_tiled"] = div(r["batched_f64"], r["tiled_g1"])
        r["f32_over_seq"] = div(r["batched_f32"], r["seq_f32"])
        r["f64_over_seq"] = div(r["batched_f64"], r["seq_f64"])
        r["f64_over_conc"] = div(r["batched_f64"], r["conc_best"])
        mx = max(((r[k] or 0, k) for k in ("tiled_g1", "mx3_single", "mx3_conc")))
        r["mx3_best"], r["mx3_best_kind"] = (mx[0] or None), mx[1]
        r["f64_over_mx3best"] = div(r["batched_f64"], r["mx3_best"])
        out[case] = r
    return out


if __name__ == "__main__":
    for host in sys.argv[1:] or ["ubuntu94"]:
        new = rows(H / "results_v130" / host / "results")
        f32, f64 = rows(H / "results_f32" / host), rows(H / "results" / host)
        (H / "results_v130" / host / "table_s10.json").write_text(json.dumps(new, indent=1), newline="\n")
        s = lambda x: "    -   " if x is None else f"{x:8.3g}"
        print(f"== {host}   value: v1.3.0 | f32 campaign | f64 campaign (2026-12-01)   [new / old]")
        for case in CASES:
            for k in ("batched_f32", "batched_f64", "seq_f32", "seq_f64", "conc_f32_mps", "conc_f64_mps", "tiled_g1", "tiled_g3",
                      "mx3_single", "mx3_conc", "f32_over_conc", "f32_over_tiled", "f64_over_tiled", "f32_over_seq", "f64_over_mx3best"):
                a, b, c = new[case][k], f32[case][k], f64[case][k]
                o = b if b else c
                x = new[case].get(k + "_R") or new[case].get(k + "_K") or ""
                if a or o:
                    print(f"{case:6s}{k:17s}{s(a)} |{s(b)} |{s(c)}  {a / o if a and o else float('nan'):6.3f}  {x}")
