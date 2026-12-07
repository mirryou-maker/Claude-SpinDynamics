"""NB48 follow-up (review item M1, 2026-11-28): precise FMR frequency by a
damped-sinusoid least-squares fit instead of the FFT arg-max (whose 5 ns record
gives 0.2 GHz bins, ~14% of f, too coarse to support a sub-percent claim).

Fits <mx>(t) = A exp(-t/tau) cos(2 pi f t + phi) + c to the stored traces
(48_results.json for Claude-SD CPU RK4 and mumax+, mx3/fmr_macrospin.out for
mumax3) and compares f with each code's own prediction
f = gamma B / (2 pi (1 + alpha^2))  (Landau-Lifshitz precession frequency).
Writes 48_fmr_fit.json."""
import json, pathlib
import numpy as np
from scipy.optimize import curve_fit

HERE = pathlib.Path(__file__).resolve().parent
B, ALPHA = 0.05, 0.005
GAMMA = {"claude-sd": 1.760859630e11,   # include/micromag/types.hpp gamma_0
         "mumax3": 1.7595e11,           # mumax3 GammaLL
         "mumax+": 1.7595e11}           # mumax+ 1.2.1 default: util/constants.py GAMMALL_DEFAULT,
                                       # Ferromagnet.gamma docstring "Default = 1.7595e11 rad/Ts"


def model(t, A, tau, f, ph, c):
    return A * np.exp(-t / tau) * np.cos(2 * np.pi * f * t + ph) + c


def fit(t, mx):
    t = np.asarray(t, float); mx = np.asarray(mx, float)
    p, cov = curve_fit(model, t, mx, p0=[mx.max(), 45e-9, 1.40e9, 0.0, 0.0], maxfev=20000)
    return dict(f_GHz=p[2] / 1e9, f_err_GHz=float(np.sqrt(cov[2, 2])) / 1e9,
                tau_ns=p[1] * 1e9, max_resid=float(np.abs(mx - model(t, *p)).max()), n=len(t))


d = json.loads((HERE / "48_results.json").read_text())
cs = d["cs"][0]; mp = d["mumaxplus"]
tbl = np.loadtxt(HERE / "mx3" / "fmr_macrospin.out" / "table.txt")
res = {"claude-sd": fit(np.array(cs["t_ns"]) * 1e-9, cs["mx"]),
       "mumax+": fit(np.array(mp["t_ns"]) * 1e-9, mp["mx"]),
       "mumax3": fit(tbl[:, 0], tbl[:, 1])}
for k, r in res.items():
    f_pred = GAMMA[k] * B / (2 * np.pi * (1 + ALPHA**2)) / 1e9
    r["gamma"] = GAMMA[k]; r["f_pred_GHz"] = f_pred
    r["rel_dev"] = (r["f_GHz"] - f_pred) / f_pred
    print(f"{k:10s} f_fit={r['f_GHz']:.6f}+-{r['f_err_GHz']:.1e} GHz  f_pred={f_pred:.6f}"
          f"  rel.dev={r['rel_dev']:+.1e}  (n={r['n']})")
(HERE / "48_fmr_fit.json").write_text(json.dumps(res, indent=1))
