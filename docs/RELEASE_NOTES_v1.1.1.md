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

## Also in v1.1.1

- Per-layer z thickness (`StructuredGrid(nx, ny, dx, dy, dz_layers)`) with an
  unequal-box Newell demagnetization kernel, energy-consistent interlayer
  exchange, CPU/GPU and replica batching (see `docs/design/layered_z_demag.md`).
- Far-field Gauss–Legendre quadrature for demagnetization tensor elements at
  large separation (`set_demag_far_field_rho`, env
  `MICROMAG_DEMAG_FAR_FIELD_RHO=0` restores the previous behaviour).
- macOS (Apple Silicon) CPU build and CI job.
