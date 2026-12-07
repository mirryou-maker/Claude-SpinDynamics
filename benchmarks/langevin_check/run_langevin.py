"""High-statistics Langevin equilibrium check of the thermal-field variance on
the batched macrospin path (BatchedMacrospinGPU, Depondt-Mertens + Philox).

A free macrospin (K1 = 0, J = 0) in a field H along z at temperature T has
<m_z> = L(xi) = coth(xi) - 1/xi, xi = mu0 Ms V H / (kB T), independent of alpha
and of the dynamics. The thermal-field variance sigma^2 enters xi_eff linearly
at small error, so a measured <m_z> pins sigma^2.  For each (xi, alpha, dt):
equilibrate t_eq, then average m_z over R replicas and n_snap snapshots
(spaced > relaxation time).  Reports <m_z>, its standard error (from the
spread of snapshot means, which are nearly independent), L(xi), and the
implied sigma^2 ratio obtained by solving L(xi * s) = <m_z> for s
(s = 1/(sigma^2 ratio) since xi ~ 1/T ~ 1/sigma^2).

Run: KMP_DUPLICATE_LIB_OK=TRUE py -3 benchmarks/langevin_check/run_langevin.py
Writes langevin_check.json next to this script.
"""
import sys, os, json, pathlib, subprocess, time
import numpy as np
from scipy.optimize import brentq

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "build/windows-msvc-cuda/python"))
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
import micromag as mm

MU0, KB = 4e-7 * np.pi, 1.380649e-23
GAMMA0 = 1.760859630e11
Ms, V, T = 580e3, 1e-24, 300.0


def L(x):
    return 1.0 / np.tanh(x) - 1.0 / x


def run(xi, alpha, dt, R, t_eq, n_snap, t_gap, seed):
    H = xi * KB * T / (MU0 * Ms * V)
    c = mm.BatchedMacrospinConfig()
    c.Ms, c.alpha, c.V, c.K1 = Ms, alpha, V, 0.0
    c.easy = mm.Vec3(0, 0, 1); c.p = mm.Vec3(0, 0, 1)
    c.H_ext = mm.Vec3(0, 0, H)
    b = mm.BatchedMacrospinGPU(R, c, dt, seed=seed)
    b.set_J([0.0] * R); b.set_T([T] * R)
    b.run(int(round(t_eq / dt)))
    means = []
    for _ in range(n_snap):
        b.run(int(round(t_gap / dt)))
        means.append(float(np.mean(b.get_mz())))
    means = np.array(means)
    mz = means.mean(); se = means.std(ddof=1) / np.sqrt(n_snap)
    s = brentq(lambda f: L(xi * f) - mz, 1e-3, 1e3)      # xi_eff / xi
    tau = (1 + alpha**2) / (alpha * GAMMA0 * MU0 * H)     # deterministic relaxation time
    return dict(xi=xi, alpha=alpha, dt=dt, R=R, t_eq=t_eq, n_snap=n_snap, t_gap=t_gap,
                H_Am=H, tau_relax_s=tau, mz=mz, se=se, L=float(L(xi)),
                dev=mz - float(L(xi)), z=(mz - float(L(xi))) / se,
                sigma2_ratio=1.0 / s)


if __name__ == "__main__":
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    cases = [  # (xi, alpha, dt, R, t_eq, n_snap, t_gap, seed)
        (1.0,  0.5,  1e-13, 32768, 10e-9, 20, 2e-9, 11),
        (3.0,  0.5,  1e-13, 32768, 10e-9, 20, 2e-9, 12),
        (10.0, 0.5,  1e-13, 32768, 10e-9, 20, 2e-9, 13),
        (3.0,  0.5,  5e-14, 32768, 10e-9, 20, 2e-9, 14),   # dt check
        (3.0,  0.05, 1e-13, 32768, 40e-9, 20, 4e-9, 15),   # small alpha
    ]
    res = []
    for cs in cases:
        t0 = time.time(); r = run(*cs); r["wall_s"] = time.time() - t0
        res.append(r)
        print(f"xi={r['xi']:5.1f} a={r['alpha']:.2f} dt={r['dt']:.0e}: <mz>={r['mz']:.5f}"
              f" +- {r['se']:.5f}  L={r['L']:.5f}  dev={r['dev']:+.5f} (z={r['z']:+.2f})"
              f"  sigma^2 ratio={r['sigma2_ratio']:.4f}  tau={r['tau_relax_s']*1e9:.2f} ns"
              f"  [{r['wall_s']:.0f} s]", flush=True)
    (HERE / "langevin_check.json").write_text(json.dumps(
        dict(repo_head=head, Ms=Ms, V=V, T=T, results=res), indent=1))
