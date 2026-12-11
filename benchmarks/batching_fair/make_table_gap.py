"""Rows of SI Table S10b (narrow tiling gaps) and the P_sw crosstalk test, from results_gap/ and heun_matched/tile*.json.
  python make_table_gap.py"""
import json, math, pathlib
H = pathlib.Path(__file__).resolve().parent; HM = H.parent / "results/heun_matched"
L = lambda p: json.loads(pathlib.Path(p).read_text())
best = lambda d: max(d.items(), key=lambda kv: kv[1]) if d else None
out = {}
for h in ("ubuntu94", "ubuntu98"):
    g = H / "results_gap" / h; csd = {}; tile = {}
    for f in ("grid", "macro"):
        for c in L(g / f"csd_batched_f32_{f}.json")["cases"]:
            csd["1" if c["case"] == "macro" else c["case"]] = {int(R): v["thr_rep_step_per_s"] for R, v in c["by_R"].items()}
    for f in ("gap", "gap32", "n1"):
        for c in L(g / f"mx3_tiled_{f}.json")["cases"]:
            tile.setdefault((c["case"], c["gap_over_size"]), {})[c["R"]] = c["thr_rep_step_per_s"]
    out[h] = (csd, {("mumax3",) + k: v for k, v in tile.items()})
csd, tile = {}, {}
for f in ("tile.json", "tile_r4096.json"):
    for r in L(HM / f)["records"]:
        if "ms_step" not in r: print("FAILED", r); continue
        n, t = str(r["side"]), r["R"] / r["ms_step"] * 1e3
        if r["solver"] == "claude-sd": csd.setdefault(n, {})[r["R"]] = t
        else: tile.setdefault((r["solver"], n, r["gap"] / r["side"]), {})[r["R"]] = t
out["rtx5060ti"] = (csd, tile)
for h, (csd, tile) in out.items():
    print("==", h)
    for (s, n, gap), v in sorted(tile.items()):
        b, t = best(csd[n]), best(v)
        print(f"{s:7s} n={n:2s} gap={gap:4.2f}  CSD {b[1]:.3e} (R={b[0]})  tiled {t[1]:.3e} (R={t[0]})  ratio {b[1]/t[1]:.3f}")
p = H / "results_gap/ubuntu98/psw_gap.json"
if p.exists():
    rows = L(p)["rows"]; S = {}
    for r in rows:
        k = (r["gap"], r["J"]); a = S.setdefault(k, [0, 0]); a[0] += r["switched"]; a[1] += r["trials"]
    Js = sorted({k[1] for k in S})
    for gap in (4, 8, 16, 48):
        zs, ds = [], []
        for J in Js:
            (a, n), (b, m) = S[gap, J], S[None, J]; pa, pb, q = a / n, b / m, (a + b) / (n + m)
            se = math.sqrt(q * (1 - q) * (1 / n + 1 / m)); zs.append((pa - pb) / se); ds.append((pa - pb, se))
        w = [1 / s ** 2 for _, s in ds]; d = sum(x * y[0] for x, y in zip(w, ds)) / sum(w); e = sum(w) ** -.5
        print(f"gap {gap}: P = {[round(S[gap, J][0]/S[gap, J][1], 4) for J in Js]} n={S[gap, Js[0]][1]}  z = {[round(z, 2) for z in zs]}  common shift {d:+.4f} +- {e:.4f} (z={d/e:.2f})")
    print("isolated", [round(S[None, J][0] / S[None, J][1], 4) for J in Js])
