# Claude-SD v1.3.0 — release notes

Feature release: a Barzilai–Borwein (BB) steepest-descent energy minimiser,
the algorithm of mumax3 `Minimize()`, on GPU and CPU. Existing solvers
(`RelaxGPU`, `MinimizeGPU`, CPU `relax()` / `minimize()`, all integrators) are
unchanged; their results are identical to v1.2.1. The only change in default
behaviour is the `.mx3` runner's `minimize()` (see below).

## New: `MinimizeBBGPU` and CPU `minimize_bb()`

mumax3 `Minimize()` is steepest descent with Barzilai–Borwein step sizes
(Exl et al., *J. Appl. Phys.* **115**, 17D118 (2014); `engine/minimizer.go`,
`cuda/minimize.cu`). Claude-SD now implements the same algorithm:

- torque `k = −m×(m×H_eff)` (precession-free; zero in cells with Ms = 0),
- Cayley update `m = ((4 − h²|k|²) m₀ + 4hk) / (4 + h²|k|²)`, then normalise,
- `Δm = m − m₀`, `Δk = k₀ − k` (mumax3 sign),
- BB1 `h = Δm·Δm / Δm·Δk` on even steps, BB2 `h = Δm·Δk / Δk·Δk` on odd
  steps, `h = h_init` when the denominator is zero,
- stop when the largest per-cell `|Δm|` over the last `samples` steps is
  `≤ stop_max_dm` (defaults 10 and 1e-6, as mumax3 `MinimizerSamples` /
  `MinimizerStop`); optional wall-clock limit (`wall_clock_s`, mumax3
  `MinimizeWallClockTime`; 0 = take no step).

**Units.** Claude-SD torques are in A/m (`m×H`), mumax3 torques in T (`m×B`).
The BB step therefore has units m/A here and 1/T in mumax3, and the default
`h_init = μ0 · 1e-4 m/A` equals mumax3's `1e-4 T⁻¹`. BB1/BB2 carry their own
units; `stop_max_dm` is dimensionless and needs no conversion.

**Differences from mumax3** (round-off level or bookkeeping): the BB1/BB2
parity follows the local step index of each run (mumax3 uses its global step
counter); `m` is normalised inside the update kernel rather than at the end of
the step; all reductions are accumulated in double precision, also in the
float32 build (mumax3: float32); `h` is kept in double.

### GPU — `MinimizeBBGPU` (`relax_gpu.hpp`)

- Same `run()` overloads as `RelaxGPU` (fixed fields, `FieldSumGPU`),
  `upload()` / `download()`.
- Per step: one fused Cayley update + normalise kernel, **one** field
  evaluation, one fused torque + multi-reduction kernel (Δm·Δm, Δm·Δk, Δk·Δk,
  max|Δm|, max|m×H|, deterministic two-pass block reduction in double), one
  5-double device-to-host copy.
- Accessors: `converged`, `steps`, `last_max_dm`, `window_max_dm` (the stop
  quantity), `max_torque` (final max|m×H| in A/m), `last_h`, and an optional
  per-step `history` (`record_history = True`).
- Masks: cells with `m = 0` (geometry applied to m) stay inert;
  `set_Ms_field()` / `set_mask()` exclude Ms = 0 / mask < 0.5 cells from the
  update and the reductions. Works on layered-z grids.
- Converges in the float32 build: the stop criterion is on Δm, not on energy
  differences (the energy line search of `MinimizeGPU` stalls in float32).

### CPU — `minimize_bb()` (`solver.hpp`)

Float64 reference with the same steps; returns a `MinimizeBBResult` (`steps`,
`converged`, `last_max_dm`, `window_max_dm`, `max_torque`, `last_h`,
`history`). Cells with `matf.Ms == 0` are excluded. CPU and GPU float64 agree
to round-off (tested: identical BB step sequence over 25 steps, final states
within 1e-7).

### Python

`MinimizeBBGPU`, `MinimizeBBGPUOptions`, `minimize_bb`, `MinimizeBBOptions`,
`MinimizeBBResult`, `MinimizeBBStep` are exported from `micromag`.

## Changed: `.mx3` `minimize()`

- `minimize()` now runs the BB minimiser: `MinimizeBBGPU` on the GPU backend
  with open boundaries, CPU `minimize_bb()` on the CPU backend (open or
  periodic; per-region Ms = 0 cells excluded). On the GPU backend with PBC the
  previous high-damping stepping fallback is kept (the GPU relax/minimise
  paths are not wired to PBC).
- `MinimizerStop`, `MinimizerSamples` and `MinimizeWallClockTime` are now
  honoured (they were previously stored as ordinary user variables and
  silently ignored).
- `MinimizeMethod = "descent"` restores the pre-1.3.0 behaviour
  (`MinimizeGPU` energy line search on GPU, stepping fallback otherwise).
- After `minimize()` the engine records `minimize_converged` and
  `minimize_steps`; a warning is printed when it did not converge.

## `recommend_integrator(goal="minimize")`

Now recommends `MinimizeBBGPU` (mumax3 equivalent `Minimize()`). The previous
reason text described mumax3 `Minimize()` as a conjugate-gradient method; that
was wrong — it is BB steepest descent (only the one-line mumax3 API
description says "steepest conjugate gradient"). The same correction was
applied to USER_GUIDE §7.4/§7.6, the CPU `minimize()` / `MinimizeGPU`
docstrings (which claimed equivalence with mumax3 `Minimize()`) and the
comments of notebooks 07 and 20. `notebooks/bench_utils.auto_integrator()`
instantiates `MinimizeBBGPU`.

## Fixes found by the user-perspective test (H6 remanence, iREMB P100)

- **GPU solver streams outlived by fields.** Every GPU solver binds its CUDA
  stream to the fields it runs (`set_stream`), and the fields keep that handle.
  Solvers used to destroy the stream in their destructor, so a later host-side
  field call (`energy()`, `accumulate()`) used a dead handle: `CUDA: invalid
  resource handle`, or an access violation when the handle had been reused.
  In `.mx3` scripts this hit `tableadd(E_total)` after `relax()` /
  `minimize()`: the demag term was silently dropped from `E_total` (the runner
  swallowed the exception), or the process crashed while writing the table.
  Solvers now take their stream from a process-wide pool
  (`gpu_stream_pool.hpp`) and return it instead of destroying it.
- **`.mx3` energies no longer drop failing terms.** `E_total` and `E_<term>`
  print a warning and report NaN for a term that fails to evaluate.
- **float32 `RelaxGPU` no longer spins to `max_steps`.** The float32 torque
  noise floor (about 1–4 A/m on a 111k-cell Co strip) can sit above the
  default 1 A/m threshold; `relax()` then ran 500 000 steps without progress
  (up to 6440 s on a 1.69M-cell grid). New `RelaxGPUOptions.stall_checks` /
  `stall_gate`: the run ends when max|m×H| is below `stall_gate × threshold`
  (default 100) and has not reached a new minimum for `stall_checks`
  consecutive checks. On by default in the float32 build (50 checks =
  10 000 steps), off in float64 (unchanged behaviour). `RelaxGPU.converged`,
  `.stopped_by_stall` and `.last_max_torque` report how a run ended, and the
  `.mx3` `relax()` warns when it stopped without reaching the threshold. On
  the H6 Co_w100 script the float32 states match float64 to RMS |Δm| = 2.7e-6.

- **GPU demag accepts per-cell Ms** (`DemagFieldGPU.set_Ms_field` /
  `set_material_field`). Before, `Msat.SetRegion` in an `.mx3` script on the
  GPU backend was silently ignored by the demag (the runner swallowed the
  missing method): fields off by up to 3.6e5 A/m. The runner now also warns
  (once) whenever a field rejects per-region parameters.
- **Ms = 0 cells carry no exchange** (mumax3 `Aex·sign(Msat)` convention), on
  CPU and GPU: a nonmagnetic region decouples its neighbours instead of
  pinning them.
- **`.mx3` `NeelSkyrmion` / `BlochSkyrmion`** are seeded as in mumax3
  `engine/config.go` (w = 8·dx, centred) instead of uniform +z.
- **`.mx3` `setgeom` on the GPU backend** works for `minimize()` (BB with a
  mask; empty cells m = 0, Ms = 0); `relax()` uses the same BB path with a
  warning; `run()`/`steps()` raise (the GPU integrators have no mask).
- **`.mx3` energies**: `E_*` evaluated before any solve now include the
  per-region materials, and `E_total` includes region-only `Ku1`.
- **`.mx3` `SetPBC`** warns that it is an approximation (all-axis periodic
  demag, k = 0 removed, Neumann exchange/DMI); the stepping fallback warns
  when it stops unconverged.

## Usage guidance

BB descent is not monotone in energy. Near equilibrium (small field steps,
settling a seeded texture) use `MinimizeBBGPU`; far from equilibrium (random
start, right after a large field change) relax first (`RelaxGPU`) and then
minimise. `MinimizeGPU` remains the choice for a monotone descent that keeps a
seeded topology (float64). See USER_GUIDE §4.4 for the comparison table.

Measured with identical OVF seeds in both codes: from a seed far from
equilibrium, BB can leave the seeded basin in Claude-SD and in mumax3
`Minimize()` alike (NB26 skyrmion: Q −0.97 → +2.01 here, → −2.32 in mumax3;
`MinimizeGPU`, `RelaxGPU` and mumax3 `Relax()` keep Q ≈ −0.87). NB26 therefore
pre-relaxes with `MinimizeGPU` (USER_GUIDE §7.4 "Choosing a minimiser").

## `.mx3`: `m.LoadFile()` and a minimize() energy guard

- `m.LoadFile("file.ovf")` loads m from an OVF file (mesh must match; vectors
  renormalised; geometry mask re-applied). Previously skipped with a warning.
- `minimize()` evaluates the total energy before and after and warns when it
  rose (`Engine.minimize_energy_rose`). BB stops on max|Δm| and can end on a
  saddle point: from 100 perturbed skyrmion seeds on a PMA film, float32
  `MinimizeBBGPU` ended 4 times and mumax3 `Minimize()` once on the same
  in-plane flux-closure saddle (energy 20× above the start), float64 never.
  mumax3 has no such check.

## New: `topological_charge_Q_mumax3()`

`topological_charge_Q_mumax3(m)` / `topological_charge_density_mumax3(m)`
use the stencil of mumax3 `ext_topologicalcharge` (`cuda/topologicalcharge.cu`):
4th-order 5-point central differences in the interior, lower-order one-sided
or central differences next to grid edges and |m| = 0 cells, averaged over
z-layers. On mumax3's own relaxed states it reproduces mumax3's value to
5×10⁻⁸ (float32 output). The default `topological_charge_Q` (2nd-order central
differences) is unchanged; for a small skyrmion on 2 nm cells the two differ
by up to ≈0.07 on the same state, so Q values compared across codes must use
the same estimator.

## Tests

- CPU: `tests/test_minimize_bb.cpp` (`[minimize_bb]`): single cell and film
  convergence, agreement with `relax()`, samples / stop / max_steps / wall
  clock, BB1/BB2 alternation, Δk sign, Ms = 0 and geometry-mask exclusion,
  layered grid.
- GPU: `tests/test_minimize_bb_gpu.cpp` (`[minimize_bb][gpu]`): the same on
  GPU, CPU↔GPU agreement, `set_Ms_field` / `set_mask`, layered grid; runs in
  all four GPU builds (float64/float32, cuFFT/VkFFT).
- CPU: `tests/test_phase_e.cpp` (`[topological_charge]`): mumax3-stencil
  estimator (uniform → 0, skyrmion → −1 closer than the 2nd-order one,
  |m| = 0 frame = vacuum).
- Python: `tests/python/test_bindings.py` — bindings, `MinimizerStop` /
  `MinimizerSamples` honoured by `.mx3` `minimize()`, `MinimizeMethod =
  "descent"`, `recommend_integrator` text.

No performance claims are made in this release; timing comparisons with
mumax3 `Minimize()` and `RelaxGPU` follow separately.
