# Claude-SD v1.1.1 — release notes (draft)

## Erratum: periodic-boundary GPU demagnetization (`DemagFieldPeriodicGPU`)

`DemagFieldPeriodicGPU` was incorrect in all releases v1.0.0–v1.1.0. Two
independent defects:

1. **Off-diagonal kernel elements.** The class used its own copy of the Newell
   helper g(x,y,z), which dropped two arctangent terms for negative arguments.
   N_xy, N_xz and N_yz were therefore wrong at negative minimum-image offsets
   (errors up to ~20 % of the largest diagonal element; in single-layer films
   N_xz and N_yz, which must vanish by symmetry, were non-zero). The host-side
   `accumulate()`, `energy()` and `energy_density()` were in error by up to
   ~0.3 Ms for non-uniform magnetization.
2. **Missing Ms on the device-pointer path.** `accumulate_gpu_ptr()`, used by
   every GPU integrator (RK4, RK45, Heun, Depondt–Mertens), `RelaxGPU`,
   `MinimizeGPU` and `FieldSumGPU`, receives the unit vector m but did not
   multiply by Ms. In GPU time integration the periodic demagnetizing field was
   therefore reduced by 1/Ms (~1e-6 for permalloy), i.e. effectively absent.

**Not affected:** uniform magnetization (the k = 0 mode is zeroed, so H = 0 in
both the correct and the defective code); the CPU `DemagFieldPeriodic`; the
open-boundary GPU demagnetization; all results in the Claude-SD paper; and
notebooks 18/19 (their states stay uniform — see
`benchmarks/periodic_gpu_audit/` on the paper-data branch).

**Affected:** any GPU simulation with periodic demagnetization and non-uniform
magnetization, including `.mx3` scripts using `SetPBC` on a GPU build. Rerun
with v1.1.1 or with the CPU backend.

**Fixes:** one shared Newell image-sum kernel for CPU and GPU (GPU = CPU to
~1e-16 Ms); Ms applied on the device-pointer path; new regression tests on a
non-uniform 3D state through the device-pointer path and on a GPU RK4
trajectory against the CPU RK4 trajectory (the previous tests used uniform m or
a 5e4 A/m tolerance and could not detect either defect).

## Erratum: thermal-noise random streams (`BatchedMacrospinGPU`, `BatchedLLGGPU`, `DepondtMertensGPU`)

The thermal field is drawn from a counter-based Philox stream; each step
takes three normals starting at `offset`, which consumes eight 32-bit outputs.
curand's `offset` counts 32-bit outputs, so any offset stride below 8 makes
consecutive steps share random words.

1. **Batched engines (v1.1.0): stride 1.** The x component of the thermal
   field at step k+4 was exactly the z component at step k (every cell and
   replica). Each component had the correct variance and was white in time,
   but the x and z noise were fully correlated at a lag of 4 steps, so the
   coarse-grained thermal field was not isotropic.
2. **`DepondtMertensGPU` (all releases): stride 3.** No linear correlation,
   but the shared words correlate the squares of the z normal at step k and
   the x normal at step k+2 (correlation -0.059). This is a much weaker
   defect; it is fixed together with item 1.

**Affected:** finite-temperature results from `BatchedMacrospinGPU`,
`BatchedLLGGPU` (including the `rare_event` splitting estimators) and, weakly,
`DepondtMertensGPU`. T = 0 runs are not affected. `HeunIntegratorGPU` (stateful
cuRAND generator) and the CPU integrators are not affected.

**Fix:** every Philox thermal kernel now uses offset = step x
`gpu::kPhiloxStepStride` with stride 8, so steps never share outputs. New
regression tests (`tests/test_batched_rng_gpu.cpp`) drive free spins at m = +y
in all three engines and require the thermal increments to be uncorrelated
across steps and components, both linearly and in their squares (stride 1
gives |corr| = 0.9999, stride 3 gives |corr of squares| = 0.06; stride 8 is at
the noise floor). Finite-temperature results from these engines should be
recomputed.

**Records:** `benchmarks/philox_stride_erratum/` documents the effect of the
defect on the paper's finite-temperature batched results: the recomputation
with the fixed build (fdd90d9) compared against the records of builds 36b9c95
(stride 1) and 405189c (stride 3), the squared-correlation diagnostic, and the
1.5 J_c0 write-error-rate excess by build. The fixed-build records themselves
are in `benchmarks/batched_finite_T/`.

## Fix: damping-only relaxers now cap the step at the Euler stability limit

`RelaxGPU::run()` and the CPU `relax()` advance m with a fixed forward-Euler
step (default `dt = 1e-12` s). For fine meshes the exchange stiffness puts this
above the explicit-Euler stability limit dt < 2/(γ'α μ0 κ), with
κ ≈ (2A/μ0Ms)·Σ 4/Δ² + 2K/μ0Ms + Ms (e.g. 0.29 ps for a 2 nm Co/Pt film,
0.49 ps for 3 nm Ms = 580 kA/m). Above the limit the relaxation never
converges: the maximum torque stays at ~1e7 A/m, the call returns at
`max_steps` without an error (unless `throw_on_max`), and the returned state is
driven by round-off — its topological charge changes with any perturbation of
the field evaluation (compiler, FFT library, precision, unrelated code changes).

From v1.1.1 both relaxers use `min(dt, relax_stable_dt(grid, mat, alpha_relax))`,
half the Euler limit (`include/micromag/relax_stability.hpp`). A step already
below the cap is unchanged (bit-identical). `RelaxGPU.last_dt` reports the step
used; `limit_dt = False` restores the old behaviour. Fields the estimate cannot
see (DMI, cubic, surface anisotropy) are covered by the factor-2 margin.

**Affected:** results obtained with the default (or another too-large) step on
fine meshes; check `steps < max_steps` or the final `max_torque_now()`. Scripts
that set a stability-limited dt (the µMAG standard-problem runners and the
`.mx3` runner) are unchanged. Audit records: `benchmarks/basin_audit/`.

## Fix: `MinimizeGPU` line search accepted uphill steps

`MinimizeGPU` decides whether to accept a trial step by comparing a line-search
energy. It computed the score `S = Σ m·H`, which is proportional to `−E`, but
accepted the step when `S` *decreased*, i.e. when the energy rose. Every
descent step was therefore rejected, `dt` was halved down to `dt_min`, and a
tiny step was then force-accepted. In practice the magnetization barely moved
from the input state: the 64×64 skyrmion phase-map audit returned the seed's
topological charge (Q ≈ 0.80) in all 64 cells after 200 000 steps. The step is
now accepted when the energy decreases. The uniform Zeeman field, whose energy
has no factor 1/2, is now weighted correctly in the line search and in the
reported energy (fixed-field overload and `ZeemanFieldGPU` members of a
`FieldSumGPU`).

Affected: every `MinimizeGPU::run` call in earlier versions, including the
`.mx3` runner's `Minimize()` on the GPU backend. Results obtained with them
should be regenerated; `RelaxGPU`, the CPU `minimize()` and the time
integrators are not affected. Regression tests: "MinimizeGPU: line search
descends and matches RelaxGPU" (now converges and reaches the same energy and
Q as `RelaxGPU`), and the layered MinimizeGPU test, which now requires both
grids to converge to the same state (they agree to 1e-5).

## Also in v1.1.1

- Per-layer z thickness (`StructuredGrid(nx, ny, dx, dy, dz_layers)`) with an
  unequal-box Newell demagnetization kernel, energy-consistent interlayer
  exchange, CPU/GPU and replica batching (see `docs/design/layered_z_demag.md`).
- Far-field Gauss–Legendre quadrature for demagnetization tensor elements at
  large separation (`set_demag_far_field_rho`, env
  `MICROMAG_DEMAG_FAR_FIELD_RHO=0` restores the previous behaviour).
- macOS (Apple Silicon) CPU build and CI job.
