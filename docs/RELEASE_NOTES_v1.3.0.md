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

## Usage guidance

BB descent is not monotone in energy. Near equilibrium (small field steps,
settling a seeded texture) use `MinimizeBBGPU`; far from equilibrium (random
start, right after a large field change) relax first (`RelaxGPU`) and then
minimise. `MinimizeGPU` remains the choice for a monotone descent that keeps a
seeded topology (float64). See USER_GUIDE §4.4 for the comparison table.

## Tests

- CPU: `tests/test_minimize_bb.cpp` (`[minimize_bb]`): single cell and film
  convergence, agreement with `relax()`, samples / stop / max_steps / wall
  clock, BB1/BB2 alternation, Δk sign, Ms = 0 and geometry-mask exclusion,
  layered grid.
- GPU: `tests/test_minimize_bb_gpu.cpp` (`[minimize_bb][gpu]`): the same on
  GPU, CPU↔GPU agreement, `set_Ms_field` / `set_mask`, layered grid; runs in
  all four GPU builds (float64/float32, cuFFT/VkFFT).
- Python: `tests/python/test_bindings.py` — bindings, `MinimizerStop` /
  `MinimizerSamples` honoured by `.mx3` `minimize()`, `MinimizeMethod =
  "descent"`, `recommend_integrator` text.

No performance claims are made in this release; timing comparisons with
mumax3 `Minimize()` and `RelaxGPU` follow separately.
