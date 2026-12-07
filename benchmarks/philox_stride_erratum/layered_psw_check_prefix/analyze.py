"""Table + figure from psw_results.json / eq_results.json."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import norm, chi2

d = json.load(open("psw_results.json"))
eq = {}
try: eq = json.load(open("eq_results.json"))
except Exception: pass
order = ["uniform 3nm x1", "uniform 1.5nm x2", "layered (1,2)", "layered (2,1)",
         "uniform 1nm x3", "uniform 1nm x3 dt/2", "layered (1,2) dt/2", "uniform 0.75nm x4",
         "uniform 0.5nm x6", "uniform 0.5nm x6 dt/2", "cubic 1nm (12x12x3)"]
order = [k for k in order if k in d]
J = np.array(d[order[0]]["J"])
full = [k for k in order if len(d[k]["J"]) == len(J)]

def probit(J, J50, w): return norm.cdf((np.log(J) - np.log(J50)) / w)

def pv(k, it=-1):
    n = np.array(d[k]["nsw"][it]); R = d[k]["R_per"]; p = n / R
    se = np.sqrt(np.maximum(p * (1 - p), 0.25 / R) / R)   # floor avoids se=0
    return p, se, R

def chi2_pair(a, b, it=-1):
    pa, sa, _ = pv(a, it); pb, sb, _ = pv(b, it)
    Ja, Jb = d[a]["J"], d[b]["J"]
    ia = [i for i, x in enumerate(Ja) if x in Jb]; ib = [Jb.index(Ja[i]) for i in ia]
    pa, pb = pa[ia], pb[ib]
    # pooled-variance binomial difference
    Ra, Rb = d[a]["R_per"], d[b]["R_per"]
    pp = (pa * Ra + pb * Rb) / (Ra + Rb)
    se = np.sqrt(np.maximum(pp * (1 - pp), 1e-4) * (1 / Ra + 1 / Rb))
    c = float((((pa - pb) / se) ** 2).sum()); dof = len(pa)
    return c, dof, float(chi2.sf(c, dof))

lines = []
lines.append("| mesh (z layers) | dt [fs] | R/J | " + " | ".join(f"J={x:.2g}" for x in J) +
             " | J50 [A/m²] | width w (ln J) |")
lines.append("|" + "---|" * (len(J) + 5))
fits = {}
for k in order:
    p, se, R = pv(k)
    Jk = np.array(d[k]["J"])
    if len(Jk) != len(J):
        cells = {x: f"{a:.3f}±{b:.3f}" for x, a, b in zip(Jk, p, se)}
        lines.append(f"| {k} | {d[k]['dt']*1e15:.2f} | {R} | " + " | ".join(cells.get(x, "–") for x in J) + " | – | – |")
        continue
    (J50, w), cov = curve_fit(probit, J, p, p0=[8e11, 0.5], sigma=se, absolute_sigma=True)
    e = np.sqrt(np.diag(cov)); fits[k] = (J50, w, e)
    lines.append(f"| {k} | {d[k]['dt']*1e15:.1f} | {R} | " +
                 " | ".join(f"{a:.3f}±{b:.3f}" for a, b in zip(p, se)) +
                 f" | {J50:.3g}±{e[0]:.1g} | {w:.3f}±{e[1]:.3f} |")
lines.append("")
lines.append("Pairwise χ² (P_sw at 0.3 ns, 7 J points, dof = 7):")
lines.append("")
lines.append("| A | B | χ² | p-value |")
lines.append("|---|---|---|---|")
pairs = [("layered (1,2)", "uniform 1nm x3"), ("layered (1,2)", "uniform 1.5nm x2"),
         ("layered (2,1)", "uniform 1.5nm x2"), ("layered (1,2)", "layered (2,1)"),
         ("uniform 1.5nm x2", "uniform 1nm x3"), ("uniform 3nm x1", "uniform 1.5nm x2"),
         ("uniform 1nm x3", "uniform 1nm x3 dt/2"), ("layered (1,2)", "layered (1,2) dt/2"),
         ("uniform 1nm x3", "uniform 0.5nm x6"), ("layered (1,2)", "uniform 0.5nm x6"),
         ("uniform 0.5nm x6", "uniform 0.5nm x6 dt/2"), ("uniform 1nm x3", "cubic 1nm (12x12x3)")]
for a, b in pairs:
    if a in d and b in d:
        c, dof, pval = chi2_pair(a, b)
        lines.append(f"| {a} | {b} | {c:.1f} (dof {dof}) | {pval:.2g} |")
if eq:
    lines.append("")
    lines.append("Thermal equilibrium at J = 0, T = 300 K (R = 256, samples 0.1–0.5 ns):")
    lines.append("")
    lines.append("| mesh | <m_perp^2>/2 of <m> | mean norm of <m> |")
    lines.append("|---|---|---|")
    for k, o in eq.items():
        lines.append(f"| {k} | {o['mt2']:.4f}±{o['mt2_se']:.4f} | {o['norm']:.4f} |")
txt = "\n".join(lines)
open("results_table.md", "w", encoding="utf-8").write(txt + "\n")
print(txt)

fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.2))
cols = {"uniform 3nm x1": "#999999", "uniform 1.5nm x2": "#0072B2", "layered (1,2)": "#D55E00",
        "layered (2,1)": "#E69F00", "uniform 1nm x3": "#009E73", "uniform 1nm x3 dt/2": "#56B4E9",
        "layered (1,2) dt/2": "#CC79A7", "uniform 0.5nm x6": "#000000", "uniform 0.75nm x4": "#666666",
        "uniform 0.5nm x6 dt/2": "#000000", "cubic 1nm (12x12x3)": "#882255"}
mk = {"cubic 1nm (12x12x3)": "^", "uniform 0.5nm x6 dt/2": "o", "layered (1,2)": "s", "layered (2,1)": "D", "layered (1,2) dt/2": "s"}
Jf = np.geomspace(J.min() * 0.9, J.max() * 1.1, 200)
for k in order:
    p, se, R = pv(k)
    Jk = np.array(d[k]["J"])
    ls = "--" if "layered" in k else "-"
    ax[0].errorbar(Jk, p, yerr=se, fmt=mk.get(k, "o"), ms=3.5, color=cols[k], capsize=2,
                   label=k, mfc="none" if "dt/2" in k else cols[k])
    if k in fits: ax[0].plot(Jf, probit(Jf, *fits[k][:2]), ls, color=cols[k], lw=0.8)
ax[0].set_xscale("log"); ax[0].set_xlabel("J (A/m²)"); ax[0].set_ylabel("P_sw (0.3 ns)")
h_, l_ = ax[0].get_legend_handles_labels(); ax[0].tick_params(labelsize=8)
ax[0].set_title("P_sw(J), T = 300 K", fontsize=10)
# width vs number of z layers
nl = {k: len(d[k]["layers_nm"]) for k in order}
for k in fits:
    J50, w, e = fits[k]
    ax[1].errorbar(nl[k] + (0.08 if "layered" in k else 0) + (0.16 if "dt/2" in k else 0), w,
                   yerr=e[1], fmt=mk.get(k, "o"), color=cols[k], capsize=2, ms=4,
                   mfc="none" if "dt/2" in k else cols[k])
ax[1].set_xlabel("number of z layers (3 nm total)"); ax[1].set_ylabel("probit width w (ln J)")
ax[1].set_xticks([1, 2, 3, 4, 6]); ax[1].tick_params(labelsize=8)
ax[1].set_title("curve width vs z discretisation", fontsize=10)
ax[1].legend(h_, l_, loc="upper left", fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig("psw_layered_vs_uniform.png", dpi=300)
