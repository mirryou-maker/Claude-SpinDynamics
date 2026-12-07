"""Item 4 figure + table: deterministic (T=0) switching time t_sw(J) from the
2 %-tilted state, analytic macrospin vs BatchedLLGGPU (1 cell, 16x16, 32x32),
and the 'switching current within t_w' read off each curve.
Reads out/jc0/*.json; writes jc0_window.csv and figures/jc0_tsw.png.
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
A = json.loads((HERE / "out/jc0/analytic.json").read_text())
runs = {}
for p in sorted((HERE / "out/jc0").glob("tsw_n*.json")):
    r = json.loads(p.read_text())
    runs[r["mesh"]] = r


def j_window(J, t, tw):
    """smallest grid J whose t_sw <= tw (the NB32 'first switching' rule)."""
    for j, ts in zip(J, t):
        if ts is not None and ts <= tw:
            return j
    return float("nan")


WINDOWS = [2e-9, 3e-9, 10e-9, 30e-9, 100e-9, 200e-9]
rows = []
for tw in WINDOWS:
    row = dict(t_window_ns=tw * 1e9,
               analytic_box=A["window_threshold"].get(f"{tw*1e9:g}ns", {}).get("J", float("nan")) / 1e12)
    for n, r in runs.items():
        row[f"sim_n{n}"] = (j_window(r["J"], r["t_sw"], tw) / 1e12) if tw <= r["t_max"] + 1e-15 else float("nan")
    rows.append(row)
keys = list(rows[0].keys())
for r in rows:
    for k in keys:
        r.setdefault(k, float("nan"))
with open(HERE / "jc0_window.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: (k != "t_window_ns", k)))
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
for r in rows:
    print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))

fig, ax = plt.subplots(figsize=(3.5 * 1.6, 2.6 * 1.6))
ax.plot(np.array(A["t_sw_curve"]["J"]) / 1e12, np.array(A["t_sw_curve"]["t"]) * 1e9, "k-", lw=1.2,
        label=f"analytic macrospin ($J_{{c0}}$={A['Jc0_box']/1e12:.3f})")
style = {1: ("o", "#0072B2", "1 cell (80×80×1.5 nm)"), 16: ("s", "#E69F00", "16×16 (5 nm)"),
         32: ("^", "#009E73", "32×32 (2.5 nm)"), 64: ("v", "#D55E00", "64×64 (1.25 nm)")}
for n, r in sorted(runs.items()):
    J = np.array(r["J"]) / 1e12
    t = np.array([np.nan if x is None else x for x in r["t_sw"]]) * 1e9
    m, c, lab = style.get(n, ("x", "0.5", f"n={n}"))
    ax.plot(J, t, m, ms=3.5, color=c, label=lab, mfc="none")
ax.axhline(3.0, color="0.5", ls=":", lw=0.8)
ax.text(0.385, 3.2, "3 ns (NB32 window)", fontsize=8, ha="right", color="0.4")
ax.axvline(A["Jc0_box"] / 1e12, color="k", ls="--", lw=0.7)
ax.set_yscale("log"); ax.set_ylim(0.8, 220)
ax.set_xlabel(r"$J$ (10$^{12}$ A m$^{-2}$)"); ax.set_ylabel(r"$t_\mathrm{sw}$ at $T=0$ (ns)")
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures/jc0_tsw.png", dpi=300)
print("wrote figures/jc0_tsw.png")
