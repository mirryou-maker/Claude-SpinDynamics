"""Summarise the F2 overhead runs (median over 5 interleaved repeats)."""
import json, statistics as st, sys
from pathlib import Path
f = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("ubuntu94_rtx2060_20261201.jsonl"))
rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
out = {}
for r in rows:
    out.setdefault((r["wl"], r["tree"] + "/" + r["mode"]), []).append(r["s_per_step"])
print("workload   variant         median ms/step  (min..max)        vs base")
for wl in ("macro", "llg", "llg_demag"):
    base = st.median(out[(wl, "base/default")])
    for v in ("base/default", "f2/default", "f2/hetero"):
        x = out[(wl, v)]
        m = st.median(x)
        print(f"{wl:10s} {v:14s} {1e3*m:9.4f}  ({1e3*min(x):.4f}..{1e3*max(x):.4f})  {100*(m/base-1):+6.2f} %")
