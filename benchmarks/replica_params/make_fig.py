"""Figure for the F2 demo — generated ONLY from psw_*.csv (run_demo.py)."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
PANELS = [("macrospin", "(a) macrospin, $\\Delta_0=45$, 5 ns pulse"),
          ("mtj16", "(b) 16$\\times$16 MTJ (demag), 3 ns pulse")]
STYLE = {"thermal": dict(color="#0072B2", marker="o", label="thermal only"),
         "thermal+sigmaK": dict(color="#D55E00", marker="s",
                                label="thermal + $\\sigma_K/K$ = 5 %"),
         "thermal+sigmaK15": dict(color="#009E73", marker="^", ms=3.0,
                                  label="thermal + $\\sigma_K/K$ = 15 %")}


def load(engine):
    p = HERE / f"psw_{engine}.csv"
    if not p.exists():
        return None
    data = {}
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = data.setdefault(r["case"], dict(x=[], p=[], lo=[], hi=[]))
            d["x"].append(float(r["J_over_Jc0"]))
            d["p"].append(float(r["P_sw"]))
            d["lo"].append(float(r["ci95_lo"]))
            d["hi"].append(float(r["ci95_hi"]))
    return data


def summary(eng, data):
    """Largest P_sw difference to 'thermal' in units of the combined 95 % half-widths,
    plus the 10-90 % width of each curve (linear interpolation in J/Jc0)."""
    import numpy as np
    ref = data["thermal"]
    for case, d in data.items():
        x, p = np.array(d["x"]), np.array(d["p"])
        w = np.interp([0.1, 0.9], p, x) if np.all(np.diff(p) >= 0) else [np.nan, np.nan]
        line = f"[{eng}] {case:17s} 10-90% width = {w[1]-w[0]:.3f} Jc0"
        if case != "thermal":
            dp = p - np.array(ref["p"])
            hw = np.hypot((np.array(d["hi"]) - np.array(d["lo"])) / 2,
                          (np.array(ref["hi"]) - np.array(ref["lo"])) / 2)
            k = int(np.argmax(np.abs(dp) / np.maximum(hw, 1e-12)))
            line += (f"; max|dP| = {np.max(np.abs(dp)):.3f}, largest |dP|/CI-halfwidth = "
                     f"{abs(dp[k]) / hw[k]:.2f} at J/Jc0 = {x[k]:.2f}")
        print(line)


def main():
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, (eng, title) in zip(axes, PANELS):
        data = load(eng)
        ax.set_title(title)
        ax.set_xlabel("$J/J_{c0}$")
        ax.set_ylabel("$P_{sw}$")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3, lw=0.5)
        if data is None:
            ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes)
            continue
        summary(eng, data)
        for case, d in data.items():
            s = STYLE[case]
            err = [[p - lo for p, lo in zip(d["p"], d["lo"])],
                   [hi - p for p, hi in zip(d["p"], d["hi"])]]
            ax.errorbar(d["x"], d["p"], yerr=err, ms=s.get("ms", 3.5), lw=1.0, capsize=2,
                        color=s["color"], marker=s["marker"], label=s["label"])
        ax.legend(loc="lower right", frameon=False)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.16, top=0.89, wspace=0.28)
    out = HERE / "psw_device_variation.png"
    fig.savefig(out, dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    main()
