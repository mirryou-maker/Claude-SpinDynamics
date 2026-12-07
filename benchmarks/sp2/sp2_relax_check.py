"""SP#2 relaxation-convergence check (2026-11-27, review item M7a).

For the small-d/lex points, the remanent <m> (H=0 point of the 21-point
[1,1,1] descent used by run_sp2_claude_sd.py and mumax3) from:
  legacy       : the pre-fix settings -- explicit damping-only step with dt from
                 the smallest cell dimension (dz, although nz=1), max 12000 steps
                 per point, threshold 3e-4 Ms = 240 A/m, 10-point descent
                 (CPU micromag.relax, the same algorithm as RelaxGPU)
  relax        : damping-only relax, fixed dt from active axes, threshold 0.1 A/m
  minimize     : steepest descent with line search, threshold 0.1 A/m
  llg          : full damped LLG with precession (CPU RK45, alpha = 0.5),
                 integrated at each field point until max|m x H| < 1 A/m (cap 4e5 steps)
The GPU RelaxGPU result is in sp2_remanence_double_diag.json (production run).
Writes sp2_relax_check.json.
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_sp2_claude_sd as sp  # noqa: E402  (GPU module; CPU classes included)
mm = sp.mm
OUT = os.path.join(HERE, "sp2_relax_check.json")
U = sp.INV_SQRT3


def cpu_stack(g, alpha=1.0):
    mat = sp.make_mat(alpha)
    zee = mm.ZeemanField(mm.Vec3(0, 0, 0))
    h = mm.EffectiveFieldSum(); h.add(mm.ExchangeField()); h.add(mm.DemagField(g)); h.add(zee)
    m = mm.VectorField3D(g); m.set_uniform(mm.Vec3(U, U, U))
    return mat, zee, h, m


def run_cpu(d, method, H=None):
    g = sp.make_grid(d)
    mat, zee, h, m = cpu_stack(g, 0.5 if method == "llg" else 1.0)
    H = sp.H_SWEEP[:sp.I_REM + 1] if H is None else H
    steps = []
    for a in H:
        zee.H_ext = mm.Vec3(a * U, a * U, a * U)
        if method == "legacy":
            cell = min(g.dx, g.dy, g.dz)
            dt = 0.2 / (1.7595e11 * (2 * sp.A / sp.Ms) * 4.0 / cell ** 2)
            steps.append(mm.relax(m, mat, h, mm.RelaxOptions(threshold=3e-4 * sp.Ms, dt=dt,
                                                              max_steps=12000)))
        elif method == "relax":
            steps.append(mm.relax(m, mat, h, mm.RelaxOptions(threshold=0.1, dt=sp.stable_dt(g),
                                                              max_steps=5_000_000)))
        elif method == "minimize":
            steps.append(mm.minimize(m, mat, h, mm.MinimizeOptions(threshold=0.1,
                                                                    max_steps=2_000_000)))
        elif method == "llg":
            integ = mm.RK45Integrator()
            n = 0
            while True:
                for _ in range(500):
                    integ.step(m, mat, h); n += 1
                if mm.max_torque(m, mat, h) < 1.0 or n > 400_000:
                    break
            steps.append(n)
    return list(mm.mean_magnetization(m)), float(mm.max_torque(m, mat, h)), steps


def run_gpu_minimize(d):
    g = sp.make_grid(d)
    mx, my, mz, diag = sp.relax_sweep(g, sp.H_SWEEP[:sp.I_REM + 1], relaxer="minimize",
                                      threshold=0.1)
    return [mx[-1], my[-1], mz[-1]], diag[-1]["max_torque_A_per_m"], [p["steps"] for p in diag]


if __name__ == "__main__":
    ds = [float(x) for x in sys.argv[1:]] or [0.5, 1.0, 2.0]
    res = {}
    for d in ds:
        row = {}
        legacy_H = np.linspace(0.5, 0.0, 10) * sp.Ms
        for meth in ("legacy", "relax", "minimize", "llg"):
            m, tq, st = run_cpu(d, meth, H=legacy_H if meth == "legacy" else None)
            row[meth] = {"m": m, "max_torque_A_per_m": tq, "steps_per_point": st}
            print(f"   d={d} {meth:13s} mx={m[0]:.6f} my={m[1]:.6f} mz={m[2]:.6f} |mxH|={tq:.3g}", flush=True)
        # GPU RelaxGPU result for the same point: sp2_remanence_double_diag.json
        res[str(d)] = row
        print(f"d/lex={d}  grid {sp.grid_dims(d)[:3]}")
        for k, v in row.items():
            print(f"   {k:13s} mx={v['m'][0]:.6f} my={v['m'][1]:.6f} mz={v['m'][2]:.6f}  "
                  f"|mxH|max={v['max_torque_A_per_m']:.3g} A/m  steps(H=0)={v['steps_per_point'][-1]}",
                  flush=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT)
