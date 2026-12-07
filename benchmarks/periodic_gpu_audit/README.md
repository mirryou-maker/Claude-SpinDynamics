# Audit: periodic-BC GPU demag (`DemagFieldPeriodicGPU`) defects, 2026-12-01

Scope: release code v1.1.0 (main checkout, HEAD 7e56a24, build
`build/windows-msvc-cuda`) against the fix commit c303684 in the
`Claude-SD-layered` worktree (branch `feat/layered-z`, build
`build/windows-msvc-cuda`, built 2026-12-01 00:48 after the source change).
No library source was modified. Python: `D:/anaconda3/python.exe` (the repo
`.venv` numpy is broken). The GPU was shared with other jobs; no timing is
claimed anywhere in this folder.

## Two defects, not one

| | Bug A: kernel off-diagonals | Bug B: missing Ms in the device path |
|---|---|---|
| Where | `src/demag_periodic_gpu.cu`, static `ng()` (Newell g) | `DemagFieldPeriodicGPU::accumulate_gpu_ptr` |
| What | atan terms guarded by `y>0`/`x>0` instead of `abs(y)>0`/`abs(x)>0` -> wrong N_xy, N_xz, N_yz wherever the 64-term stencil touches a negative coordinate (all minimum-image / image offsets) | copies unit `m` into the FFT buffer without multiplying by Ms (open-BC `DemagFieldGPU` does `scale_copy(..., Ms)`); the comment "M was packed as Ms*m" is only true for the host path |
| Effect | host `accumulate()`, `energy()`, `energy_density()`: field error 0.4-36 % of Ms for non-uniform m (table below) | every GPU integrator / RelaxGPU / MinimizeGPU / FieldSumGPU path sees H_demag x (1/Ms) (1.25e-6 for permalloy): periodic demag is effectively OFF in all GPU dynamics |
| Since | c1d312c (2026-06-19, Phase J5) -> all tags v1.0.0-v1.1.0 | same |
| Fixed in c303684? | **yes** (shared `periodic_kernel_real`; GPU == CPU to 1e-16 Ms) | **no** (still present; confirmed by `ms_scaling_confirm.py`) |
| CPU `DemagFieldPeriodic` | correct (same `abs(x)>0` guards as the validated open-BC `DemagField::newell_g`, unchanged since 07c395f; bitwise equal to the fixed shared kernel with far-field switch off) | n/a (CPU only has the host path) |

Uniform m is unaffected by both (k = 0 mode is zeroed).

## Files

| Script | Output | What |
|---|---|---|
| `kernel_replica.py` | `kernel_replica.log`, `kernel_*.npz` | numpy replica of both g helpers, periodic image sums, error per tensor component |
| `field_dump.py` + `field_compare.py` | `field_*.npz`, `field_compare.log` | H from CPU and GPU periodic demag, v1.1.0 vs fixed build, 7 grids x 5 states |
| `integrator_path_check.py`, `integrator_path_check2.py` | `integrator_path*_*.log` | GPU RK4/Heun/RK45 with periodic demag hardly move m (Bug B) |
| `ms_scaling_confirm.py` | `ms_scaling_confirm_*.log` | GPU(Ms=8e5) == CPU(Ms=1) to 8.9e-16 -> root cause of Bug B |
| `demo_divergence_check.py` | `demo_divergence_fixed_*.log` | host fields agree to 1e-10 A/m but RK4 trajectories diverge -> led to Bug B |
| `rerun_affected.py` + `rerun_compare.py` | `rerun_*.npz/log`, `rerun_compare.log/json`, `*_19_periodic_gpu_llg_loop.png` | NB19 verbatim rerun, NB18 physics rerun, illustrative film demo; both builds |

## Results (details in the logs)

See `field_compare.log`, `rerun_compare.log`, `ms_scaling_confirm_*.log`.

Key numbers:
- Kernel (`kernel_replica.log`): diagonal elements exact; off-diagonal error
  2-21 % of max|N_diag| (as large as the true off-diagonal itself); spurious
  N_xz/N_yz in single-layer films where the true value is 0 by symmetry.
- Host field (`field_compare.log`): v1.1.0 GPU vs CPU max|dH| = 0.003-0.36 Ms
  (random m 0.26-0.36 Ms; vortex 0.08-0.16 Ms; spirals/cycloids 0.004-0.12 Ms;
  small-amplitude spin waves 0.003-0.01 Ms). Fixed build: <= 7e-16 Ms. CPU
  v1.1.0 == CPU fixed (far-field off) bit-for-bit.
- Integrator path (`integrator_path2_*.log`, `ms_scaling_confirm_*.log`): one
  RK4 step moves m by 8e-10 with periodic demag vs 8e-4 with open demag; GPU
  trajectory with Ms = 8e5 equals the CPU trajectory with Ms = 1 to 8.9e-16 in
  the fixed build -> H_demag/Ms. Same in v1.1.0 (plus Bug A at 5e-5).
- Reruns (`rerun_compare.log`): NB19 RMS 3.81e-16 in both builds (== published),
  mz identical (diff 0), m stays uniform; NB18 physics identical (diff 0),
  uniform. Illustrative film demo: GPU vs CPU differ by up to 1.96 (mean 0.51)
  in BOTH builds -> Bug B.

Published uses of `DemagFieldPeriodicGPU` (repo-wide search of notebooks/,
benchmarks/, examples/, apps/, tests/, paper/, plus other D:/Claude-Code-R
projects): only NB18, NB19 and `tests/test_demag_periodic_gpu.cpp`; the .mx3
runner maps `SetPBC` + GPU to it, but no shipped .mx3 script uses `SetPBC`.
FEM-SpinDynamics' `DemagFieldPeriodicGPU` name is an alias of its own FEM
class (not affected). NB18 and NB19 start from (and stay in) uniform m, where
both defects give exactly zero error, so their published outputs are unchanged.
No manuscript number depends on the periodic GPU demag.

Why the tests did not catch it: GPU-vs-CPU tests used uniform m (zero
periodic demag) or an in-plane spiral with a 5e4 A/m (6 % of Ms) tolerance;
no test runs a GPU integrator with periodic demag.

## Errata / release-note draft (English)

> **Periodic-boundary GPU demagnetization (`DemagFieldPeriodicGPU`) was
> incorrect in all releases v1.0.0-v1.1.0.** (i) Its private Newell helper
> dropped two arctangent terms of g(x,y,z) for negative arguments, so the
> off-diagonal tensor elements N_xy, N_xz, N_yz were wrong (errors up to
> ~20 % of the largest diagonal element); the host-side `accumulate()`,
> `energy()` and `energy_density()` were in error by up to ~0.3 Ms for
> non-uniform magnetization. (ii) The device-pointer path used by every GPU
> integrator, `RelaxGPU`, `MinimizeGPU` and `FieldSumGPU` did not multiply m by
> Ms, so in GPU time integration the periodic demagnetizing field was reduced
> by a factor 1/Ms (~1e-6), i.e. effectively absent. Uniform magnetization was
> unaffected (its periodic demag field is zero by construction). The CPU class
> `DemagFieldPeriodic`, the open-boundary GPU demag, and all results in the
> paper and in notebooks 18/19 (which use uniform states) are unaffected.
> Users who ran GPU simulations with periodic demag - directly or through
> `.mx3` scripts with `SetPBC` on a GPU build - should rerun them with
> v1.1.1, or on the CPU backend. Fixed in v1.1.1: the GPU class now uses the
> same image-sum kernel as the CPU class (agreement 1e-16 Ms), scales m by
> Ms in the device path, and the GPU tests compare non-uniform states and a
> GPU-integrated trajectory against the CPU at round-off tolerance.

(The v1.1.1 sentence assumes Bug B is fixed before tagging; c303684 fixes
only Bug A.)
