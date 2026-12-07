"""F2 demo: device-to-device variation + thermal fluctuation in ONE batched run.

P_sw(J) of an STT-MRAM free layer at T = 300 K for
  (A) thermal only           (every replica the same device, K = K0)
  (B) thermal + device spread (each replica a different device, K_r = K0(1 + 0.05 xi_r))
  (C) macrospin only: sigma_K/K = 15 % (sensitivity: when does the spread become visible?)
using the F2 per-replica parameters (set_K1). Both cases use the SAME seed
(common random numbers: identical Philox streams), so the only difference
between A and B is the anisotropy spread.

Two engines:
  macrospin : BatchedMacrospinGPU, retire-on-switch (m_z < -0.5) during the pulse
  mtj16     : BatchedLLGGPU 16x16x1 (40 nm x 40 nm x 1.5 nm, 2.5 nm cells),
              exchange + uniaxial + demag + STT + thermal; P_sw = <m_z> < 0 at pulse end

Writes psw_<engine>.csv (J, J/Jc0, case, n, n_sw, P_sw, Wilson 95% CI) and a
meta JSON. Figure: make_fig.py (from the CSVs only).

Usage:
  python run_demo.py macrospin  [--trials 5000]
  python run_demo.py mtj16      [--trials 200]
Set MICROMAG_ROOT to a checkout/worktree whose build has the F2 API
(BatchedMacrospinGPU.set_K1); default = this repository.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# 2026-12-02 RNG-fix recompute: build from env CSD_PY, source CSD_SRC, provenance
# (hard commit check) via ../prov.py. Physics, trials and seed unchanged.
sys.path.insert(0, str(HERE.parent))
import prov as P_  # noqa: E402
mm = P_.import_micromag(os.environ["CSD_PY"])
PROV = P_.prov(mm, os.environ["CSD_SRC"], os.environ["CSD_PY"])

MU0 = 4e-7 * math.pi
KB = 1.380649e-23
E = 1.602176634e-19
HBAR = 1.054571817e-34

# free layer (CoFeB-like)
MS = 1.1e6          # A/m
ALPHA = 0.01
D_FREE = 1.5e-9     # m
DIAM = 40e-9        # m (macrospin: disk; mtj16: 40 nm square)
P_POL = 0.6         # ε = P/2 at Λ = 1
T_K = 300.0
SIGMA_K = 0.05      # σ_K / K
DELTA0 = 45.0       # target thermal stability factor of the macrospin


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def jc0(keff, alpha=ALPHA):
    """Zero-temperature critical current density (macrospin, PMA, Λ=1)."""
    hk = 2 * keff / (MU0 * MS)
    eta = P_POL / 2
    return (2 * E / HBAR) * (alpha / eta) * MU0 * MS * hk * D_FREE


def k_spread(R, seed, sigma=SIGMA_K):
    rng = np.random.default_rng(seed)
    return 1.0 + sigma * rng.standard_normal(R)


def run_macrospin(trials, seed):
    V = math.pi * (DIAM / 2) ** 2 * D_FREE
    K0 = DELTA0 * KB * T_K / V
    Jc = jc0(K0)
    jr = np.round(np.linspace(0.8, 2.4, 17), 3)
    R = len(jr) * trials
    J = np.repeat(jr * Jc, trials)
    cfg = mm.BatchedMacrospinConfig()
    cfg.Ms, cfg.alpha, cfg.V, cfg.K1 = MS, ALPHA, V, K0
    cfg.easy = mm.Vec3(0, 0, 1); cfg.p = mm.Vec3(0, 0, 1)
    cfg.d_free, cfg.P, cfg.Lambda = D_FREE, P_POL, 1.0
    dt, t_eq, t_pulse = 1e-13, 1e-9, 5e-9
    rows, timing = [], {}
    # extra sensitivity case (macrospin only): sigma_K/K = 15 %
    for case, sig in (("thermal", 0.0), ("thermal+sigmaK", SIGMA_K), ("thermal+sigmaK15", 0.15)):
        b = mm.BatchedMacrospinGPU(R, cfg, dt, seed)
        if sig > 0:
            b.set_K1(list(K0 * k_spread(R, seed + 1, sig)))
        b.set_T([T_K] * R)
        b.set_J([0.0] * R)
        t0 = time.perf_counter()
        b.run(int(round(t_eq / dt)))            # thermal equilibration at J = 0
        b.enable_retire(-0.5)
        b.set_J(list(J))
        b.run(int(round(t_pulse / dt)))
        timing[case] = time.perf_counter() - t0
        sw = np.array(b.get_reason()) == 1
        for i, x in enumerate(jr):
            k = int(sw[i * trials:(i + 1) * trials].sum())
            lo, hi = wilson(k, trials)
            rows.append((x * Jc, x, case, trials, k, k / trials, lo, hi))
    meta = dict(engine="macrospin", Ms=MS, alpha=ALPHA, d_free=D_FREE, diameter=DIAM,
                V=V, K0=K0, Delta0=DELTA0, Jc0=Jc, P=P_POL, T=T_K, sigma_K=SIGMA_K,
                dt=dt, t_eq=t_eq, t_pulse=t_pulse, trials=trials, R=R, seed=seed,
                switch_criterion="retired when m_z < -0.5 during the pulse",
                wall_s=timing)
    return rows, meta


def run_mtj16(trials, seed):
    nx = 16
    dx = DIAM / nx
    keff = 1.6e5          # effective PMA of the patterned cell (incl. shape) — see meta
    K1 = keff + 0.5 * MU0 * MS * MS   # bulk-equivalent K1; thin-film shape removed by demag
    Jc = jc0(keff)
    jr = np.round(np.linspace(1.2, 2.2, 11), 3)
    R = len(jr) * trials
    J = np.repeat(jr * Jc, trials)
    g = mm.StructuredGrid(nx, nx, 1, dx, dx, D_FREE)
    cfg = mm.BatchedLLGConfig()
    cfg.Ms, cfg.alpha, cfg.A, cfg.K1 = MS, ALPHA, 1.5e-11, K1
    cfg.easy = mm.Vec3(0, 0, 1); cfg.p = mm.Vec3(0, 0, 1)
    cfg.d_free, cfg.P, cfg.Lambda = D_FREE, P_POL, 1.0
    dt, t_eq, t_pulse = 2e-14, 0.2e-9, 3e-9
    rows, timing = [], {}
    for case in ("thermal", "thermal+sigmaK"):
        b = mm.BatchedLLGGPU(R, g, cfg, dt, seed)
        b.enable_demag()
        if case != "thermal":
            # device-to-device spread of the INTERFACE anisotropy: K_eff,r = keff(1+0.05 xi)
            b.set_K1(list(keff * k_spread(R, seed + 1) + 0.5 * MU0 * MS * MS))
        b.set_uniform(0, 0, 1)
        b.set_T([T_K] * R)
        b.set_J([0.0] * R)
        t0 = time.perf_counter()
        b.run(int(round(t_eq / dt)))
        b.set_J(list(J))
        b.run(int(round(t_pulse / dt)))
        timing[case] = time.perf_counter() - t0
        mz = np.array(b.get_avg_m()).reshape(R, 3)[:, 2]
        sw = mz < 0
        for i, x in enumerate(jr):
            k = int(sw[i * trials:(i + 1) * trials].sum())
            lo, hi = wilson(k, trials)
            rows.append((x * Jc, x, case, trials, k, k / trials, lo, hi))
    meta = dict(engine="mtj16", nx=nx, dx=dx, Ms=MS, alpha=ALPHA, A=1.5e-11, d_free=D_FREE,
                keff=keff, K1=K1, Jc0_macrospin_estimate=Jc, P=P_POL, T=T_K, sigma_K=SIGMA_K,
                sigma_K_applies_to="K_eff (interface PMA); demag shape term unchanged",
                dt=dt, t_eq=t_eq, t_pulse=t_pulse, trials=trials, R=R, seed=seed,
                switch_criterion="<m_z> < 0 at pulse end", wall_s=timing)
    return rows, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["macrospin", "mtj16"])
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()
    if a.engine == "macrospin":
        rows, meta = run_macrospin(a.trials or 5000, a.seed)
    else:
        rows, meta = run_mtj16(a.trials or 64, a.seed)
    out = HERE / f"psw_{a.engine}.csv"
    with open(out, "w", encoding="utf-8") as f:
        f.write("J_A_per_m2,J_over_Jc0,case,n,n_sw,P_sw,ci95_lo,ci95_hi\n")
        for r in rows:
            f.write(f"{r[0]:.6e},{r[1]:.3f},{r[2]},{r[3]},{r[4]},{r[5]:.6f},{r[6]:.6f},{r[7]:.6f}\n")
    gpu = os.popen("nvidia-smi --query-gpu=name --format=csv,noheader").read().strip()
    # was module=str(ROOT): NameError (ROOT undefined after the 2026-12-02 port); fixed 2026-12-04
    meta.update(gpu=gpu, module=str(getattr(mm, "__file__", os.environ["CSD_PY"])), date=time.strftime("%Y-%m-%d %H:%M"))
    meta["provenance"] = PROV
    (HERE / f"psw_{a.engine}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    for r in rows:
        print(f"  J/Jc0={r[1]:.3f} {r[2]:15s} P_sw={r[5]:.3f} [{r[6]:.3f},{r[7]:.3f}]")


if __name__ == "__main__":
    main()
