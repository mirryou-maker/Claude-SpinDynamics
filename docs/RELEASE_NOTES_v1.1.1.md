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

## Erratum: thermal noise in the replica-batched engines (`BatchedMacrospinGPU`, `BatchedLLGGPU`)

The batched engines (v1.1.0) drew the thermal field from a counter-based
Philox stream with offset = step. One draw of three normals consumes eight
32-bit outputs while the offset advances by one, so consecutive steps
overlapped: the x component of the thermal field at step k+4 was exactly the
z component at step k (every cell and replica). Each component still had the
correct variance and was white in time, but the x and z noise were fully
correlated at a lag of 4 steps, so the coarse-grained thermal field was not
isotropic.

**Affected:** finite-temperature results from `BatchedMacrospinGPU` and
`BatchedLLGGPU` (including the `rare_event` splitting estimators built on
`BatchedMacrospinGPU`). T = 0 runs are not affected.
**Not affected:** `DepondtMertensGPU`, `HeunIntegratorGPU` and the CPU
integrators (DepondtMertensGPU has always used offset = 3*step, which has no
overlap).

**Fix:** the batched engines now use the same offset stride as
`DepondtMertensGPU` (`gpu::kPhiloxStepStride = 3`). New regression tests
(`tests/test_batched_rng_gpu.cpp`) check that thermal increments of free spins
show no cross-step or cross-component correlation (the old stream gives
|corr| = 0.9999; the fixed stream is at the 1/sqrt(n) noise floor).
Results computed with the batched engines at T > 0 should be recomputed.

## Also in v1.1.1

- Per-layer z thickness (`StructuredGrid(nx, ny, dx, dy, dz_layers)`) with an
  unequal-box Newell demagnetization kernel, energy-consistent interlayer
  exchange, CPU/GPU and replica batching (see `docs/design/layered_z_demag.md`).
- Far-field Gauss–Legendre quadrature for demagnetization tensor elements at
  large separation (`set_demag_far_field_rho`, env
  `MICROMAG_DEMAG_FAR_FIELD_RHO=0` restores the previous behaviour).
- macOS (Apple Silicon) CPU build and CI job.
