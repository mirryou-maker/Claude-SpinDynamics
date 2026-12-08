"""Minimizer benchmark cases (v1.3.0, plan phase D / C8).

Each case is a list of "stages": (B_ext [T] vector, solver call). All solvers
start from the same initial state and see the same field schedule.

  strip_Py   permalloy strip 100 x 2000 x 30 nm (25x500x8 cells), remanence
             after saturation along a field tilted 1.5 deg from y; 9 field steps
             B_max*[1, .6, .35, .2, .1, .05, .02, .01, 0], B_max = 1.2 mu0 Ms.
  strip_Co   Co strip 200 x 2000 x 50 nm (54x512x14 cells), same protocol.
  sp4_S      muMAG SP#4 film (500x125x3 nm, 200x50x1 cells) relaxed at B=0
             from uniform(1, 0.1, 0) (one stage).
  skx_<i>    Pt/Co 192x192x3 nm skyrmion film (64x64x1, 3 nm cells),
             mumax3 NeelSkyrmion(1,-1) seed (OVF), four (K, D) points of the
             8x8 phase map, one stage.
"""
import math

MU0 = 4e-7 * math.pi
SCHED = [1.0, 0.6, 0.35, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0]
TILT = math.radians(1.5)


def strip(name, grid, cell, Ms, A):
    Bmax = 1.2 * MU0 * Ms
    u = (math.sin(TILT), math.cos(TILT), 0.0)
    return dict(name=name, grid=grid, cell=cell, Ms=Ms, A=A, Ku=0.0, D=0.0,
                m0=("uniform", u),
                stages=[tuple(f * Bmax * c for c in u) for f in SCHED])


SKX_K = [0.2e6 + i * (1.0e6 / 7) for i in range(8)]
SKX_D = [0.5e-3 + j * (4.5e-3 / 7) for j in range(8)]
SKX_POINTS = [(5, 2), (3, 4), (6, 6), (2, 6)]   # (ik, jd): skyrmion collapses to uniform (Q 0.015) / skyrmion (-0.885) / skyrmion near Dc (-0.85) / above Dc(K_eff) (-0.79 to -0.81)


def skx(ik, jd):
    return dict(name=f"skx_K{ik}_D{jd}", grid=(64, 64, 1), cell=(3e-9, 3e-9, 3e-9),
                Ms=580e3, A=15e-12, Ku=SKX_K[ik], D=SKX_D[jd],
                m0=("ovf", "../basin_audit/mumax3_NeelSkyrmion_1_m1_seed_64x64_3nm.ovf"),
                stages=[(0.0, 0.0, 0.0)])


CASES = [
    strip("strip_Py", (25, 500, 8), (4e-9, 4e-9, 3.75e-9), 8.0e5, 1.3e-11),
    strip("strip_Co", (54, 512, 14), (200e-9 / 54, 2000e-9 / 512, 50e-9 / 14), 1.4e6, 3.0e-11),
    dict(name="sp4_S", grid=(200, 50, 1), cell=(2.5e-9, 2.5e-9, 3e-9), Ms=8.0e5, A=1.3e-11,
         Ku=0.0, D=0.0, m0=("uniform", (1.0, 0.1, 0.0)), stages=[(0.0, 0.0, 0.0)]),
] + [skx(ik, jd) for ik, jd in SKX_POINTS]

BY_NAME = {c["name"]: c for c in CASES}


def mx3_script(c, solver, seed_path=None):
    """mumax3 script for case c; times only the solver calls (now()/since()) and
    counts solver steps with `step` (engine NSteps, incremented per minimizer step)."""
    nx, ny, nz = c["grid"]; dx, dy, dz = c["cell"]
    L = [f"SetGridSize({nx}, {ny}, {nz})", f"SetCellSize({dx:.9e}, {dy:.9e}, {dz:.9e})",
         f"Msat = {c['Ms']:.9e}", f"Aex = {c['A']:.9e}", "alpha = 0.5"]
    if c["Ku"]:
        L += [f"Ku1 = {c['Ku']:.9e}", "AnisU = vector(0, 0, 1)"]
    if c["D"]:
        L += [f"Dind = {c['D']:.9e}"]
    kind, v = c["m0"]
    L += [f"m = Uniform({v[0]:.9e}, {v[1]:.9e}, {v[2]:.9e})" if kind == "uniform"
          else f'm.LoadFile("{seed_path}")']
    L += ["tsum := 0.0"]
    for i, B in enumerate(c["stages"]):
        L += [f"B_ext = vector({B[0]:.9e}, {B[1]:.9e}, {B[2]:.9e})",
              "t0 := now()" if i == 0 else "t0 = now()",
              "n0 := step" if i == 0 else "n0 = step",
              f"{solver}()",
              "tsum = tsum + since(t0).Seconds()",
              f'print("STAGE", {i}, since(t0).Seconds(), step - n0)']
    L += ['print("SOLVER_S", tsum)', 'saveas(m, "m_final")']
    return "\n".join(L) + "\n"
