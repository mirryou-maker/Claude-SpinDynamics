# Erratum records: Philox offset stride in the thermal kernels

Supporting material for the erratum "thermal-noise random streams" in
`docs/RELEASE_NOTES_v1.1.1.md`. The fixed-build records that the paper uses
are in `../batched_finite_T/`; this folder documents how the defect affected
the finite-temperature results of the batched engines, by comparing those
records with the records of the defective builds.

## The defect

Each thermal step draws three normals from a counter-based Philox stream,
which consumes eight 32-bit outputs, but the offset advanced by fewer than
eight outputs per step, so consecutive steps shared random words:

| Build | Engines | Offset stride | Effect |
|---|---|---|---|
| up to 36b9c95 (v1.1.0 line) | `BatchedMacrospinGPU`, `BatchedLLGGPU` | 1 | H_x(step k+4) = H_z(step k) in every cell and replica |
| 405189c (intermediate) and all releases of `DepondtMertensGPU` | batched engines (405189c), `DepondtMertensGPU` | 3 | no linear correlation; squares of z at step k and x at step k+2 correlated (−0.059, `diag/`) |
| fdd90d9 (fix) | all thermal kernels | 8 | steps disjoint; `[rng]` regression tests |

`HeunIntegratorGPU`, the CPU integrators and all T = 0 runs are not affected.
`INVENTORY.md` lists every paper item that came from an affected engine.

## Contents

| Path | What |
|---|---|
| `diag/rng_sqcorr.cu`, `diag/rng_sqcorr_ubuntu98.txt` | squared-correlation diagnostic of stride 3 (4.2M samples) |
| `diag_405189c/` | full rerun with build 405189c (stride 3): Fig. 6a record, WER records, batching-accuracy records, figures, logs |
| `diag_405189c/out/diag_stride8/` | 405189c patched to stride 8 (bit-identical to fdd90d9 for the macrospin) |
| `logs/diag_405189c/` | `[rng]` and GPU unit-test logs of 405189c |
| `compare_fp.py` → `fp_summary.csv`, `fp_compare.csv` | Fig. 6a: 36b9c95 record vs fdd90d9 vs 405189c, per point |
| `wer/compare_wer.py` → `wer_compare.csv` | every WER number of the paper, 36b9c95 records vs fdd90d9 records |
| `wer/compare_pooled.py` → `wer_pooled_old_vs_new.csv` | pooled 8-run WER estimates, per point |
| `wer/extra_i15.py`, `wer/results_extra/`, `logs/extra_i15.log` | extra 1.5 J_c0, Δt = 1e-13 s weighted-ensemble runs with new seeds (5000–5007, 6000–6007) on 36b9c95 and fdd90d9 |
| `wer/analyze_extra.py` → `excess_i15_builds.csv`; `wer/excess_by_build.py` → `excess_i15_by_build.csv` | tail excess at 1.5 J_c0 by build |
| `psw_acc/compare_psw.py` → `psw_acc_compare.csv` | batching-accuracy P_sw, 36b9c95-era records vs fdd90d9 |
| `mesh_summary.csv/.json`, `mesh_point_compare.csv` | NB32 thresholds of the fdd90d9 records together with the 36b9c95 regeneration, the earlier figure cache and notebook 32d, through the same estimators (written by `../batched_finite_T/analyze_mesh.py`) |
| `layered_psw_check_prefix/` | 300 K layered-vs-uniform P_sw records, scripts and figure of the 36b9c95-era layered build (worktree c303684, stride 1): χ² = 67 result, probit widths 0.29 → 0.72; also its T = 0 J_c0 check (`jc0_*`), which uses no thermal noise. Superseded for the paper by `../batched_finite_T/layered/` |
| `queue98.sh` | ubuntu98 queue including the extra 1.5 J_c0 runs |
| `verify_erratum.py` → `verify_erratum.csv` | recomputes the comparison numbers below from the raw records |
| `README_recompute_log_20261204.md`, `verify_tables_20261204.py/.csv` | working log of the recomputation (Korean) and the check script as run on 2026-12-04, before the folder was split (its paths refer to the earlier single-folder layout) |

## Effect on the results

**Fig. 6a (macrospin, Fokker–Planck comparison).** No significant change:
χ² 21.0 (36b9c95) and 21.7 (fdd90d9) for 26 points; new vs old per point
χ² = 25.7/26, max|z| 2.23; J/J_c0 at P = 0.5 1.037 in both.

**Write-error rate at 1.5 J_c0, Δt = 1e-13 s.** With stride 1 the pooled
weighted-ensemble estimates exceeded the Fokker–Planck reference by up to
4.9% at t ≥ 3 ns (|z| up to 3.36), which had been read as time-step error.
Mean excess over t ≥ 3 ns per run, pooled by build:

| Build (stride) | Runs | Mean excess ± SE | z vs FP |
|---|---|---|---|
| 36b9c95 (1) | 24 | +2.5 ± 1.1% | +2.25 |
| 405189c (3) | 16 | −0.9 ± 1.1% | −0.77 |
| fdd90d9 (8) | 24 | −0.7 ± 1.1% | −0.62 |

Welch test stride 1 vs 8: t = 2.04, p = 0.047; stride 3 vs 8: p = 0.91. The
excess is attributed to the defect (weak evidence, p ≈ 0.05); with the fix the
1.5 J_c0 estimates agree with the reference at both time steps, and no
time-step error is detected. Other WER numbers changed within their
statistical errors (`wer_compare.csv`); the fixed-threshold estimator at
2 J_c0 moved from 0.969–1.150 to 0.766–1.000 of the reference in the far tail
(per point χ² 23.4/15, p ≈ 0.08).

**NB32 mesh study.** Thresholds of the 36b9c95 regeneration (rule time step)
0.2986/0.2617/0.2427/0.2408 vs fdd90d9 0.2976/0.2605/0.2435/0.2359 for
8/16/32/64 cells. The 64×64 time-step sensitivity of the 36b9c95 records
(J = 0.23: P = 0.27 at the rule step vs 0.51 at half step) disappears with
the fix (0.28 vs 0.28).

**Batching accuracy.** Largest single change f32 batched at J = 2.6e11:
0.500 → 0.410 (z = −2.04); all fixed-build runs agree with the independent
references (`psw_acc_compare.csv`).

**Layered grids at 300 K (Supplementary Section S12).** The conclusion
reversed. The 36b9c95-era record (`layered_psw_check_prefix/` in this folder) gave
χ² = 67 (p = 6e-12) between layered (1,2) and uniform 1 nm × 3 grids and a
probit width growing from 0.29 (one layer) to 0.72 (six layers); with the fix
all grids agree (χ² 3.4–9.9, p ≥ 0.19) and the width is 0.242–0.255 for one to
six layers. The apparent non-convergence in dz was produced by the defect.

**`DepondtMertensGPU`.** The paper uses it at T > 0 only in two unit tests;
both values are unchanged within their stated precision
(`../batched_finite_T/logs/dm_tests_fdd90d9_local5060ti.txt`).

## Verification

`D:/anaconda3/python.exe verify_erratum.py` (no GPU): 30 checks, 0 mismatches
(2026-12-05). The current-result checks are in
`../batched_finite_T/verify_tables.py`.
