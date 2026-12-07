# Claude-SD v1.2.1 — release notes

Bug-fix release. No solver kernel changes; simulation results are identical
to v1.2.0.

## `recommend_integrator()` covers every integrator and returns the mumax3 equivalent

`recommend_integrator()` (Python) previously chose only among Heun, RK4 and
RK45, also for `goal="relax"`, and recommended Heun for all finite-temperature
runs. It now selects among all GPU integrators and minimisers:

| Situation | Recommendation | mumax3 equivalent |
|---|---|---|
| T > 0, no spin torque | `DepondtMertensGPU` | `SetSolver(2)` (closest) |
| T > 0 with STT/SOT (`spin_torque=True`) | `HeunIntegratorGPU` | `SetSolver(2)` |
| `goal="relax"` (alias `"converge"`) | `RelaxGPU` | `Relax()` |
| `goal="minimize"` | `MinimizeGPU` | `Minimize()` |
| T = 0 dynamics | Heun / RK4 / RK45 from α and the Heun phase-error estimate (unchanged) | `SetSolver(2/4/5)` |

- The returned dict has two new keys: `mumax3` (the matching mumax3 call) and
  `mumax_solver` (the `SetSolver` index, or `None` for `Relax()`/`Minimize()`).
  The report printed with `verbose=True` shows the mumax3 equivalent.
- The phase-error estimate uses the solvers' `gamma_0` (1.760859630e11
  rad T⁻¹ s⁻¹) instead of mumax3's 1.7595e11.
- An unknown `goal` now raises `ValueError`.
- New keyword `spin_torque` (default `False`).
- `notebooks/bench_utils.auto_integrator()` instantiates all six choices and
  logs the mumax3 equivalent from the recommendation.
- New tests: `tests/python/test_bindings.py::test_recommend_integrator_*`
  (14 cases).

## Other fixes

- `DepondtMertensGPU`: header status comment and Python docstring updated —
  finite-temperature (Philox, Stratonovich) and adaptive stepping are
  implemented; the spin-torque path is not wired (unchanged behaviour).
- `benchmarks/results/results_io.make_record()`: the `hw` field defaulted to a
  hard-coded "RTX 5060 Ti" label; it now reads the GPU name from `nvidia-smi`
  (override with `hw=` or `CSD_BENCH_HW`). The eight magnum.np records in
  `benchmarks/results/ubuntu98_3070ti/magnumnp_records_20261207.json`, measured
  on the RTX 3070 Ti, are relabelled accordingly (timings unchanged).
- USER_GUIDE §7.6 integrator table and §8 quick reference updated
  (`MinimizeGPU` is a steepest-descent minimiser).
- Paper figure script `make_f0.py` (Fig. 1 architecture diagram) corrected.
