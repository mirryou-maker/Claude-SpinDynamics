# .mx3 compatibility check: the 18 distributed scripts in Claude-SD and mumax3 — 2026-12-30

Audit item B2 (`paper/review/full_audit_20261230.md`): the manuscript states that 15 of the
18 distributed `.mx3` scripts give matching results and 3 stop with an error by design
(main L123–124, L1234–1237; SI L893–898), but no comparison output was archived.
This is a functional record run, not a timing benchmark (wall times in `results.json`
are only there to show what ran; they are not performance claims).

## How it was run

- Command (repo root): `D:\anaconda3\python.exe benchmarks/mx3_compat_20261230/run_compat.py`
  (comparison only, no reruns: add `--skip-mumax --skip-csd`).
- Commit `17e9310` (v1.3.2 + audit fixes), branch `fix/audit-20261230`; the only modified
  tracked file in the tree was `benchmarks/paper_figs/scirep/showcase/figure/make_walker_cmp.py`
  (not used here).
- Host: local Windows PC, NVIDIA GeForce RTX 5060 Ti (driver 610.88), 2026-12-30 20:25–20:45 KST.
  `bench_guard check --host local` reported BUSY (campus security services, CPU 40%), no lock held;
  acceptable because nothing here is timed.
- Claude-SD: `micromag.run_mx3(script, outdir, strict=True)` from `build/windows-msvc-cuda/python`
  (float64 cuFFT build, built 2026-12-30 18:10 after the last source commit), GPU backend,
  one subprocess per script.
- mumax3: `D:/Claude-Code-R/mumax3/mumax3.exe` = **mumax 3.12** (commit 6e5c98bb, go1.26.0, CUDA 12.9),
  `-gpu 0 -cache runs/_mumax_kernel_cache -f`. (The paper's throughput data used 3.11.1; the SI
  sentence on this check names 3.12, which is what was used.)
- Every script ran unmodified (copied into `runs/<name>/`). Outputs: `runs/<name>/<name>.out/`
  (mumax3) and `runs/<name>/csd.out/` (Claude-SD), stdout/stderr in `mumax_stdout.txt`,
  `csd_stdout.txt`.

## What is compared, and the tolerance

- Tables: every column the two tables share (`mx`, `my`, `mz`, energies). Claude-SD writes the
  table as `csd.out/m.txt`, mumax3 as `table.txt` (file names differ; columns match).
  Static tables (t constant, e.g. minimize()/relax() loops) are compared row by row.
  Time-dependent tables are compared at mumax3's output times, with the Claude-SD trace linearly
  interpolated, whenever the row times differ (adaptive steps overshoot output times differently)
  or the row counts differ (see notes).
- Saved `m` files with the same name in both outputs: average ⟨m⟩ over magnetic cells, geometry
  mask, per-cell |Δm| statistics.
- Verdict MATCH: |Δ⟨m_i⟩| ≤ 0.01 at every compared table row and saved state, energies within 1 %
  (relative), same geometry mask, same row count (or compared at equal t).

## Result (`results.csv`, `results.json`)

| script | verdict | largest difference |
|---|---|---|
| examples/mx3/bext_ac | MATCH | ⟨m⟩ 1.5e-3 |
| examples/mx3/disk | MATCH | ⟨m⟩ 1.9e-5 |
| examples/mx3/loop_test | MATCH | ⟨m⟩ 8.6e-5 |
| examples/mx3/regions | MATCH | ⟨m⟩ 3.8e-5 |
| examples/mx3/relax_demo | MATCH | ⟨m⟩ 4.7e-4 |
| examples/mx3/sp4 | **MISMATCH (marginal)** | ⟨m_y⟩ 0.0138 at t = 0.84 ns (⟨m_x⟩ ≤ 0.005); final ⟨m⟩ (−0.9846, 0.1260, 0.0433) mumax3 vs (−0.9835, 0.1370, 0.0426) CS |
| notebooks/mx3/dw_motion | MATCH | ⟨m⟩ 9.3e-4 (CS warns that SetSolver(4)+FixDt runs as fixed-step RK4) |
| notebooks/mx3/fmr_macrospin | MATCH | ⟨m⟩ 2.4e-3 at equal t; mumax3 table has 5000 rows (it skips the t = 4 ps row), CS 5001 |
| notebooks/mx3/skyrmion_sot | CSD_ERROR (by design) | `FixedLayer is not supported` |
| notebooks/mx3/sot_thermal | CSD_ERROR (by design) | `temp is not supported` |
| notebooks/mx3/sp1_phase | MATCH | ⟨m⟩ 3.1e-4, E_total 1.8e-3 rel. |
| notebooks/mx3/sp3_hysteresis | **MISMATCH** | rows B = 0 and −10 mT: mumax3 (0.683, 0.288) and (0.441, 0.448), CS (0.853, 0.000) and (−0.350, 0.071); the other 29 rows agree to ≤ 2.1e-5. CS's minimize() loop switches (⟨m_x⟩ < 0) at −10 mT, mumax3's at −20 mT |
| notebooks/mx3/sp3_llg | **MISMATCH** | row B = 0 only: mumax3 (0.853, 0.000), CS (0.683, 0.288); the other 30 rows agree to ≤ 3.6e-3; both switch at −20 mT |
| notebooks/mx3/sp4_field_a | MATCH | ⟨m⟩ 9.2e-3 at equal t; mumax3 writes 500 rows (no row at t = 1 ns), CS 501 |
| notebooks/mx3/stt_switching | CSD_ERROR (by design) | `FixedLayer is not supported` |
| notebooks/mx3/test_etotal | MATCH | E_total 4.1e-4 rel. |
| notebooks/mx3/test_tbl | MATCH | 0 |
| notebooks/mx3/walker_breakdown | MATCH | ⟨m⟩ 3.1e-4 |

Count at the stated tolerance: **12 MATCH, 3 MISMATCH, 3 stop with an error in Claude-SD by
design** (all three mumax3 runs completed). The three mismatches are not script-interpretation
failures: sp4 differs by 1.4 percentage points in ⟨m_y⟩ during the post-reversal ringing, and the
two SP#3 loops land in different states at one or two field steps near remanence, where the film
is bistable (the codes even swap which one cants at B = 0 between the minimize() and relax() loops).
