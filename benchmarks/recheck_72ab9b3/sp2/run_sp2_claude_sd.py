"""쨉MAG Standard Problem 2 ??Claude-SD.

Rectangular prism L : d : t = 5 : 1 : 0.1.  Material is parameterised only by the
exchange length lex = sqrt(2A/(쨉0 Ms^2)); results depend on d/lex.

Deliverables (the 쨉MAG SP#2 observables):
  1. Remanent magnetisation after saturating along the body diagonal [1,1,1]
     and removing the field:  <Mx>/Ms and <My>/Ms vs d/lex.
  2. Coercive field Hc along [1,1,1] (where the projection m쨌[1,1,1] crosses 0).

Published 쨉MAG SP#2 submissions (ctcms.nist.gov/~rdm/std2/results.html):
  small d/lex (<= ~9):   <Mx>/Ms = 1.000, <My>/Ms ~ 0 (near-uniform state along
                         the long axis);
  d/lex = 30:            <Mx>/Ms ~ 0.963, <My>/Ms ~ 0.076;
  Hc/Ms ~ 0.057 (small-particle limit) falling to ~0.046 at d/lex = 30.

Protocol (identical to benchmarks/sp2/sp2_crosssolver.py, mumax3 relax()):
  saturate m = (1,1,1)/sqrt3, then step H along [1,1,1] through
  H = Hsat*(1 - 2 i/(NPTS-1)), Hsat = 0.5 Ms, NPTS = 21 (step 0.05 Ms);
  relax at every point, continuing from the previous equilibrium.
  Remanence = the i = 10 (H = 0) point.

2026-11-27 fix: the previous version set the RelaxGPU step from the SMALLEST
cell dimension (dz = t/nz = 0.28 nm at d/lex = 0.5) even though nz = 1 (no z
exchange neighbour), giving dt ~ 7e-16 s, and capped max_steps at 12000 per
field point, so the d/lex = 0.5 and 1 runs stopped long before equilibrium
(m_y = 0.53 / 0.33).  dt is now set from the cell sizes along axes that
actually have exchange neighbours (n > 1) plus the demag rate, the torque
threshold is 1 A/m, the step cap is large, and non-convergence is reported.

Usage:  D:/anaconda3/python.exe run_sp2_claude_sd.py [double] [d_over_lex ...]
Env:    SP2_RELAXER = relax (RelaxGPU, default) | minimize (MinimizeGPU)
                      | minimize_bb (MinimizeBBGPU = mumax3 Minimize(), default stop)
"""
import os, sys, math, json
import numpy as np

os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"D:/Claude-Code-R/Claude-SpinDynamics/build/windows-msvc-cuda/python")
import micromag as mm  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "double"

# Material (values are arbitrary; only lex matters). Use permalloy-like.
Ms  = 8e5
A   = 13e-12
mu0 = 4e-7 * math.pi
GAMMA = 1.7595e11
lex = math.sqrt(2 * A / (mu0 * Ms * Ms))
INV_SQRT3 = 1.0 / math.sqrt(3.0)

# Cells per lex (resolution) and cell cap -- shared with sp2_crosssolver.py.
CELLS_PER_LEX = float(os.environ.get("SP2_CPL", "1.5"))
MAX_CELLS     = int(os.environ.get("SP2_MAXCELLS", "100000"))
RELAXER       = os.environ.get("SP2_RELAXER", "relax")
THRESHOLD     = float(os.environ.get("SP2_THRESHOLD", "1.0"))   # |m x H|max [A/m]

NPTS = 21
H_SWEEP = 0.5 * Ms * (1.0 - 2.0 * np.arange(NPTS) / (NPTS - 1))   # +0.5Ms .. -0.5Ms
I_REM = (NPTS - 1) // 2                                            # H = 0


def grid_dims(d_over_lex):
    """Prism L=5d, d, t=0.1d, dx ~ lex/CELLS_PER_LEX, capped at MAX_CELLS."""
    d = d_over_lex * lex
    L = 5.0 * d
    t = 0.1 * d
    dx = lex / CELLS_PER_LEX
    nx = max(2, round(L / dx))
    ny = max(2, round(d / dx))
    nz = max(1, round(t / dx))
    while nx * ny * nz > MAX_CELLS:
        nx = max(2, nx // 2); ny = max(2, ny // 2); nz = max(1, nz // 2)
    return nx, ny, nz, L / nx, d / ny, t / nz


def make_grid(d_over_lex):
    nx, ny, nz, dx, dy, dz = grid_dims(d_over_lex)
    return mm.StructuredGrid(nx, ny, nz, dx, dy, dz)


def make_mat(alpha=1.0):
    m = mm.Material()
    m.Ms = Ms; m.A_exchange = A; m.K_uniaxial = 0.0
    m.alpha = alpha
    return m


def stable_dt(g):
    """Explicit damping-only step: exchange rate summed over axes WITH
    neighbours (n > 1) + the demag/Zeeman rate (~ gamma mu0 Ms)."""
    inv2 = sum(4.0 / h ** 2 for n, h in ((g.nx, g.dx), (g.ny, g.dy), (g.nz, g.dz)) if n > 1)
    omega = GAMMA * (2 * A / Ms) * inv2 + GAMMA * mu0 * 1.5 * Ms
    return 0.25 / omega


def relax_sweep(g, H_amp, relaxer=RELAXER, threshold=THRESHOLD, max_steps=None,
                dt=None):
    """Quasistatic field sweep along [1,1,1]; each point continues from the
    previous equilibrium. Returns (mx, my, mz, diag) arrays normalised to Ms."""
    mat = make_mat(1.0)
    demag = mm.DemagFieldGPU(g)
    exch  = mm.ExchangeFieldGPU(g)
    u = np.array([INV_SQRT3, INV_SQRT3, INV_SQRT3])
    zee  = mm.ZeemanFieldGPU(g, mm.Vec3(0, 0, 0))
    fsum = mm.FieldSumGPU(); fsum.add(exch); fsum.add(zee)

    if relaxer == "relax":
        rel = mm.RelaxGPU(g); o = mm.RelaxGPUOptions()
        o.dt = stable_dt(g) if dt is None else dt
        o.threshold = threshold
        o.max_steps = max_steps or 4_000_000
        o.check_every = 200
    elif relaxer == "minimize":
        rel = mm.MinimizeGPU(g); o = mm.MinimizeGPUOptions()
        o.threshold = threshold
        o.max_steps = max_steps or 2_000_000
        o.dt_init = stable_dt(g)
    elif relaxer == "minimize_bb":   # mumax3 Minimize() algorithm, default stop (max|dm|<=1e-6)
        rel = mm.MinimizeBBGPU(g); o = mm.MinimizeBBGPUOptions()
        o.max_steps = max_steps or 2_000_000
    else:
        raise ValueError(relaxer)

    m0 = mm.VectorField3D(g)
    m0.set_uniform(mm.Vec3(INV_SQRT3, INV_SQRT3, INV_SQRT3))
    rel.upload(m0)
    m_cpu = mm.VectorField3D(g)
    probe = mm.RelaxGPU(g)

    n = len(H_amp)
    mx = np.zeros(n); my = np.zeros(n); mz = np.zeros(n)
    diag = []
    for i, amp in enumerate(H_amp):
        zee.H_ext = mm.Vec3(amp*u[0], amp*u[1], amp*u[2])
        steps = rel.run(mat, demag, fsum, o)
        rel.download(m_cpu)
        mx[i], my[i], mz[i] = mm.mean_magnetization(m_cpu)
        probe.upload(m_cpu)
        tq = probe.max_torque_now(mat, demag, fsum)
        conv = (bool(rel.converged) if relaxer == "minimize_bb"
                else bool(tq < threshold * 1.0001 or int(steps) < o.max_steps))
        diag.append({"H_over_Ms": amp / Ms, "steps": int(steps),
                     "max_torque_A_per_m": float(tq), "converged": conv})
    return mx, my, mz, diag


def remanence(d_over_lex, **kw):
    """H=0 point of the descending branch (points i = 0..I_REM)."""
    g = make_grid(d_over_lex)
    mx, my, mz, diag = relax_sweep(g, H_SWEEP[:I_REM + 1], **kw)
    return g, mx[-1], my[-1], mz[-1], diag


def coercivity(d_over_lex, **kw):
    """Hc/Ms = field where m쨌[1,1,1] crosses zero on the descending branch."""
    g = make_grid(d_over_lex)
    u = INV_SQRT3
    mx, my, mz, _ = relax_sweep(g, H_SWEEP, **kw)
    proj = (mx + my + mz) * u
    for i in range(NPTS - 1):
        if proj[i] == 0 or (proj[i] > 0) != (proj[i + 1] > 0):
            f = -proj[i] / (proj[i + 1] - proj[i])
            return (H_SWEEP[i] + f * (H_SWEEP[i + 1] - H_SWEEP[i])) / Ms
    return float("nan")


HC_STEP, HC_N = 0.002, 40      # must match sp2_crosssolver.py


def run_coercivity(sweep):
    """Fine coercivity protocol (identical to sp2_crosssolver.py --coercivity):
    11-point descent +0.5Ms -> 0, then H = -k*HC_STEP*Ms, k = 1..HC_N."""
    H = np.concatenate([H_SWEEP[:I_REM + 1], -HC_STEP * Ms * np.arange(1, HC_N + 1)])
    out = os.path.join(_HERE, f"sp2_coercivity_{TAG}.csv")
    rows = []
    for d in sweep:
        g = make_grid(d)
        mx, my, mz, diag = relax_sweep(g, H)
        fine = np.concatenate([[mx[I_REM] + my[I_REM] + mz[I_REM]],
                               (mx + my + mz)[I_REM + 1:]]) * INV_SQRT3
        hc = float("nan")
        for k in range(len(fine) - 1):
            if (fine[k] > 0) != (fine[k + 1] > 0):
                hc = (k + fine[k] / (fine[k] - fine[k + 1])) * HC_STEP
                break
        ok = all(p["converged"] for p in diag)
        rows.append((d, hc, HC_STEP / 2, int(ok)))
        print(f"[Claude-SD Hc] d/lex={d:g}  Hc/Ms={hc:.4f} +- {HC_STEP/2:.4f}  converged={ok}",
              flush=True)
        np.savetxt(out, np.array(rows), delimiter=",", fmt="%.8g",
                   header="d_over_lex,Hc_over_Ms,Hc_halfbracket,all_points_converged", comments="")


if __name__ == "__main__":
    sweep = [float(x) for x in sys.argv[2:]] or [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    if os.environ.get("SP2_MODE") == "coercivity":
        run_coercivity(sweep)
        sys.exit(0)
    print(f"[Claude-SD {TAG}] SP#2  lex={lex*1e9:.3f} nm  cells/lex={CELLS_PER_LEX}  "
          f"relaxer={RELAXER}  threshold={THRESHOLD} A/m")
    print(f"{'d/lex':>7}{'grid':>14}{'<mx>/Ms':>10}{'<my>/Ms':>10}{'<mz>/Ms':>10}"
          f"{'steps@H=0':>11}{'|mxH|@H=0':>11}")
    # One full +Hsat -> -Hsat sweep per d (exactly the mumax3 protocol):
    # remanence = H=0 point (i = I_REM); Hc from the same sweep.
    out = os.path.join(_HERE, f"sp2_remanence_{TAG}.csv")
    diag_path = os.path.join(_HERE, f"sp2_remanence_{TAG}_diag.json")
    rem, diags = [], {}
    for d in sweep:
        g = make_grid(d)
        mx, my, mz, diag = relax_sweep(g, H_SWEEP)
        proj = (mx + my + mz) * INV_SQRT3
        hc = float("nan")
        for i in range(NPTS - 1):
            if (proj[i] > 0) != (proj[i + 1] > 0):
                f = -proj[i] / (proj[i + 1] - proj[i])
                hc = (H_SWEEP[i] + f * (H_SWEEP[i + 1] - H_SWEEP[i])) / Ms
                break
        ok = all(p["converged"] for p in diag)
        rem.append((d, mx[I_REM], my[I_REM], mz[I_REM], hc, int(ok)))
        diags[str(d)] = {"grid": [g.nx, g.ny, g.nz], "cell_m": [g.dx, g.dy, g.dz],
                         "sweep": diag, "mx": mx.tolist(), "my": my.tolist(), "mz": mz.tolist()}
        r = diag[I_REM]
        print(f"{d:>7.2f}{f'{g.nx}x{g.ny}x{g.nz}':>14}{mx[I_REM]:>10.4f}{my[I_REM]:>10.4f}"
              f"{mz[I_REM]:>10.4f}{r['steps']:>11d}{r['max_torque_A_per_m']:>11.3g}"
              f"   Hc/Ms={hc:.4f} all_converged={ok}", flush=True)
        # write after every point (long runs)
        np.savetxt(out, np.array(rem), delimiter=",", fmt="%.10g",
                   header="d_over_lex,mx_over_Ms,my_over_Ms,mz_over_Ms,Hc_over_Ms,all_points_converged",
                   comments="")
        with open(diag_path, "w") as f:
            json.dump({"relaxer": RELAXER, "threshold_A_per_m": THRESHOLD,
                       "cells_per_lex": CELLS_PER_LEX, "max_cells": MAX_CELLS,
                       "H_sweep_over_Ms": (H_SWEEP / Ms).tolist(), "i_remanence": I_REM,
                       "points": diags}, f, indent=1)
    print(f"\nwrote {out}")
