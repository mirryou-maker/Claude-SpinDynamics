# Claude-SD v1.3.1 — release notes

Correctness release. Two classes of silent error are removed: integrators that kept using old inputs after
a parameter changed, and `.mx3` script statements that were ignored or only partly honoured. The physics
kernels are unchanged.

## Integrators: changed inputs always take effect

A GPU integrator object that had already taken steps could continue with old values when an input was
changed between two steps.

| Integrator | What was reused | Changes that were missed in v1.3.0 |
|---|---|---|
| `RK4IntegratorGPU` (graph replay) | kernel arguments in the CUDA graph | parameter setters of DMI, anisotropy, exchange (mask, regions, coupling), magnetoelastic, RKKY, surface anisotropy and spatial Zeeman fields, per-cell demag Ms |
| `HeunIntegratorGPU` at T = 0 | as above | the same, and spin-torque parameters |
| `RK45IntegratorGPU`, CPU `RK45Integrator` | last slope of the previous step (FSAL) | any field, torque or material change, and a new state from `upload()`; affects the first stage of the next step, so every step for a time-dependent field |

Every GPU field, demag and torque object now carries a revision number that changes with each setter
(`graph_revision.hpp`); graphs are re-captured and the stored slope is recomputed when it differs. The CPU
`RK45Integrator` no longer reuses the slope (7 instead of 6 field evaluations per step). T = 0 Heun steps
with spin torques run without a graph. `invalidate_graph()` is still available but not needed.

**Who is affected:** scripts that change a parameter on a live integrator, e.g. field or current sweeps with
one integrator object, or `B_ext(t)` with RK45. Creating a new integrator per value, as the notebooks and
benchmark scripts do, was not affected. Size of the RK45 effect in a test (5 GHz field, 1 ps steps, 1 ns):
4 × 10⁻³ in m.

`set_dt` of the fixed-step GPU integrators rejects steps that are not positive. New: `dt_current` of both
RK45 integrators can be set, to land exactly on an end time.

## `.mx3` runner: no silent deviations

**A statement that cannot be honoured now stops the script** with `Mx3Error`, the line number and exit
code 1. Before, unsupported statements were skipped, some without any message (`Temp = 300`,
`FixedLayer = …`, misspelt names, `FixDt`). `run_mx3(..., strict=False)` / `--lenient` restores
warn-and-skip, now with a message in every case. New option `--cpu`.

Now working as in mumax3:

- `FixDt`; `SetSolver`, `MaxErr`, `MaxDt`, `MinDt` also on the CPU backend.
- `run(t)` ends exactly at `t` (adaptive runs used to overshoot by up to one step while the clock was set to `t`).
- Defaults: `alpha = 0` (was 0.5), `Pol = 1` (was 0.5), `anisU` unset (was z; `Ku1` alone now gives no
  anisotropy), `Msat = 0` in regions that were not given a value (was 8 × 10⁵ A/m), `RandomMag()` reproducible.
  `Msat` must be set.
- Without `FixDt` every `SetSolver(n)` is error-controlled. Solvers 1, 2 and 4 used a fixed step from the
  exchange limit alone, which is wrong for strong fields on coarse cells.
- `relax()` on the CPU backend ends on a torque criterion. It stopped when ⟨m⟩ changed little, which a
  symmetric vortex or domain wall does before it is relaxed.
- Boundary cells of `rect`, `square`, `cuboid`, `cylinder` as in mumax3; cells added by a second `setgeom`
  get random m (they kept m = 0).
- Variables declared with `:=` in a `for` or `if` block end with it. `SetRegion(-1, …)` means all regions.
- `vortex(circ, pol)` (arguments were ignored), `twodomain(...)`; new `antivortex`, `RandomMagSeed`.
- Global assignments reset values set with `SetRegion`; `SetRegion(0, …)` without `defregion`;
  `m.SetRegion` with any initial state; `m.SetCell`.
- `alpha += …`, `MaxErr /= …` and similar change the setting (they only changed a script variable).
- `B_ext(t)` is evaluated at the midpoint of each step, with the step limited by `MaxErr`; other variables in
  the expression keep the value they had at the assignment.
- `tableAutoSave` / `autosave` write at the start of the run, count from the time they were set, and can be
  replaced. Table columns (`B_ext`, energies, `tableAddVar`) are evaluated at the time of the row. A new run
  replaces the old table file.
- `saveas(m, "name")` writes `name.ovf` (was `name000000.ovf`) and does not use up a number.
- `E_total` includes bulk DMI and excludes a disabled demag; `E_exch` includes DMI, as −½ Σ M·B; `E_Zeeman`
  uses per-region `Msat`. `E_exch` with DMI and regions on the GPU no longer gives NaN.
- `tableAdd(B_ext)`, `tableAddVar`, `expect`, `expectV`, `m.comp(i).average()`, parameter names, energies and `t` in expressions.
- Per-region `Msat` reaches the DMI fields; per-region `alpha` is used on the CPU backend (error on GPU).

Still unsupported, now as errors: finite temperature, Slonczewski torque, `SetPBC` with non-zero counts,
cubic and second-order anisotropy, and others — see User Guide, Appendix A.

Check against mumax3 3.12 with the 18 scripts in `examples/mx3` and `notebooks/mx3`: 15 run to the end and
reach the same final state (largest difference of any component of ⟨m⟩: 1.1 × 10⁻² after 1 ns of SP#4
dynamics, of which the different gyromagnetic ratios, 1.76086 and 1.7595 × 10¹¹ rad/(T s), and the mumax3
demag kernel accuracy account for most: with γ equal and `DemagAccuracy = 20` it is 1.7 × 10⁻³; ≤ 5 × 10⁻⁴
for the static ones). The other three (`sot_thermal`, `stt_switching`, `skyrmion_sot`) stop at `Temp` or
`FixedLayer`.

## Examples: SP#4 field

Five C++ apps, notebooks 01, 03, 04, 05 and 28 and two documentation examples applied SP#4 field A as
(−24.6, 4.3) kA/m instead of (−24.6, 4.3) mT = (−19.58, 3.42) kA/m. They now use the standard's field.
`sp4_gpu_1ns` also starts from the relaxed S-state: ⟨mₓ⟩(1 ns) = −0.984, t_switch = 138 ps.

## Tests

CPU: 272 C++ test cases. GPU: 184, in the double, float32, cuFFT and VkFFT builds. Python: new
`tests/python/test_mx3.py`.
