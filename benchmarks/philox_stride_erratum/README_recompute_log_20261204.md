*(English translation; the original Korean text is in README_recompute_log_20261204.ko.md.)*

> Archive note of 2026-12-05: this document is the record of the recomputation work of 2026-12-02 to 04 (originally `benchmarks/rng_fix_recompute_20261202/README.md`). That folder was renamed to `benchmarks/batched_finite_T/`, and the build-to-build comparison and diagnostic material was moved to this folder (`philox_stride_erratum/`). The paths below follow the old layout. §10 NB31 is for the macrospin without shape anisotropy; the current result is in `batched_finite_T/README.md` §7.

# Recomputation of the T>0 results of the batched engines after the thermal-noise RNG fix (2026-12-02)

Those finite-temperature results of the manuscript (Scientific Reports resubmission) that come from the batched GPU engines (`BatchedMacrospinGPU`, `BatchedLLGGPU`) were recomputed with **fdd90d9** (Philox offset stride = 8 in all thermal-noise kernels).

- 2026-12-04: §4–8 were filled in and §9 was applied to the manuscript (`paper/tex/main.tex`, `supplementary.tex`, `cover_letter.tex`). The previous versions are `paper/old/*_pre_rngfix_20261204.tex`. Nothing was committed, pushed or tagged, and `docs/design/` was not touched.
- The list of targets is in `INVENTORY.md`.
- The result first run with 405189c (stride 3) is kept only as a diagnostic record in `diag_405189c/`. **It is not for the manuscript.**

> Status (2026-12-04): all computations are done and all sections are final. Numerical verification is `verify_tables.py` (see "Verification" below).

## 0. Provenance and build

- **Source**: `git archive fdd90d9` was unpacked into `~/work/rng_fix/csd` on both hosts.
  - The commit was checked with `git get-tar-commit-id` and also written to `SOURCE_COMMIT`.
  - `kPhiloxStepStride = 8ull` was also checked.
- **Build**:
  - ubuntu94: RTX 2060, sm_75, CUDA 13.3. conda `femsd`. f64 and f32.
  - ubuntu98: RTX 3070 Ti, sm_86, driver 580.178. Python uses `femsd`, and the CUDA toolkit borrowed nvcc 12.6 from conda `csdb` (`femsd` has no nvcc or ninja). Only f64 was built.
  - Both used `-Dpybind11_DIR=$(python -m pybind11 --cmakedir) -DCMAKE_POLICY_VERSION_MINIMUM=3.5`.
- **`[rng]` tests** (`logs/rng_tests_fdd90d9_ubuntu9{4,8}.txt`): on both hosts 3 cases, 9 assertions passed.
  - Linear correlation ≤0.011, squared correlation ≤0.0114, var_x/var_z = 0.998–1.003 (ubuntu98 log; the ubuntu94 log has only pass/fail).
- **Provenance enforcement**: `prov.py` refuses to run if `SOURCE_COMMIT` does not start with fdd90d9. It also aborts if `mm.__version__` differs from the source declaration.
- **Record contents**: every record has the commit, `__version__`, host, GPU and driver, nvcc, GPU utilization and other processes at run time, date, parameters, seed, dt and N.
- **Nature of the runs**: these were functional runs, so no bench lock was taken. Several queues of this work shared the GPUs of both hosts. At the start there were no GPU jobs of other users, and AMR `run_conv` was not running either.

## 1. Fig. 6a: P_sw and the Fokker–Planck comparison (`run_fp.py`, `compare_fp.py` → `fp_summary.csv`, `fp_compare.csv`)

Parameters, seeds (T0=1, sweep=2024, dt_check=777), dt (1e-13; subset 2e-14) and N (2000 per point, 26 points) are the same as in the manuscript. The run host is ubuntu98.

| | Manuscript (36b9c95, stride 1) | **fdd90d9** | Diagnostic: 405189c (stride 3) |
|---|---|---|---|
| χ² (26 points) | 21.0 | **21.7** | 21.3 |
| i(P=0.5) sim [95% bootstrap CI] | 1.037 [1.034, 1.042] | **1.037 [1.034, 1.042]** | 1.041 [1.036, 1.045] |
| i(P=0.5) FP | 1.038 | 1.038 | 1.038 |
| T=0 instability (100 ns) | 1.002 | 1.002 | 1.002 |
| dt=2e-14 subset P_sim (i=0.90/0.96/1.00/1.06/1.14) | 0.063/0.192/0.357/0.585/0.846 | 0.063/0.194/0.348/0.593/0.8115 (max\|z\| 1.90 against FP) | — |

- Per-point new values versus the manuscript: χ² = 25.7/26, max|z| 2.23. **There is no statistically significant change.**
- The diagnostic build with only stride 8 added on top of 405189c is **bitwise identical** to fdd90d9. This is as expected because the macrospin does not use the DM kernel.

## 2. F1 WER: Fig. 6b,c, SI S11 (`wer/`, `wer_compare.csv`, `wer_pooled_old_vs_new.csv`)

The stages, grids, seeds, G=256, Rg=256, τ and dt of `benchmarks/wer_splitting/run_wer_splitting.py` were used unchanged (`wer/run_wer_splitting.py`). The FP reference table `fpref.csv` does not depend on random numbers, so it was copied as is. The summary was computed with `wer/make_figures.py` and the manuscript numbers with `wer/compare_wer.py`, in the same way. Applying this method to the old results reproduces all manuscript values.

| Manuscript number | Manuscript (stride 1) | **fdd90d9** | Verdict |
|---|---|---|---|
| WE / direct MC (13 points) | 0.955–1.033, \|z\|≤2.14 | 0.990–1.042, \|z\|≤2.51 | within range (maximum over 13 points) |
| fixed-threshold (kill −0.5) / MC | 0.938–1.055, \|z\|≤2.08 | 0.946–1.053, \|z\|≤1.79 | same |
| fixed-threshold (kill 0) / MC | 0.780–0.940, z ≥ −17.8, "6–22% lower" | 0.818–0.935, z ≥ −21.1, "6–18% lower" | same conclusion |
| direct MC vs FP | \|z\|≤0.96 | \|z\|≤1.73 | within range |
| pooled/FP, WE 1.5 J_c0, dt=5e-14 | 0.993–1.021, 1.42 | 0.988–1.014, 0.74 | same |
| pooled/FP, WE 1.5 J_c0, dt=1e-13 | **1.005–1.049, 3.36** | **0.992–1.018, 1.46** | **changed (§3)** |
| pooled/FP, WE 2 J_c0 | 0.984–1.004, 0.90 | 0.991–1.009, 1.04 | same |
| pooled/FP, WE 3 J_c0 | 0.985–1.004, 0.64 | 0.979–1.009, 0.77 | same |
| pooled/FP, fixed-threshold 2 J_c0 | **0.969–1.150, 1.91** | **0.766–1.000, 3.58** | **changed**. Biased low in the tail. Per-point new values versus manuscript χ² = 23.4/15 (p ≈ 0.08) |
| WE dispersion | 0.45–1.34 | 0.66–1.58 | changed |
| χ² (8 runs vs FP, 8 dof, WE) | 0.3–15.3 | 1.5–17.2 | changed |
| "within 2.1% down to 7×10⁻¹¹" | 2.1%, 7.3×10⁻¹¹ | **2.1%, 7.3×10⁻¹¹** | same |
| 2·3 J_c0 tail (<1e-6) lowest ratio | 0.984 / 0.985 ("up to 1.6% below", \|z\|≤0.90) | 0.995 / 0.979 (\|z\|≤0.77) | "up to 2.1% below" |
| dt check, 2 J_c0 (1e-13 vs 5e-14) | within 1.25σ | within 1.48σ | changed |
| efficiency table WE (WER ~0.1–0.5) | 0.57 / 0.28 / 0.68 | 0.41 / 0.28 / 0.56 | |
| efficiency table WE (~2e-3) | 12 / 13 / 4.7 | 11 / 12 / 3.7 | |
| efficiency table WE (~3e-6) | 2.7e3 / 2.9e3 | 2.9e3 / 2.9e3 | |
| efficiency table WE (~1.5e-9) | 4.2e6 / 2.5e6 / 2.0e6 | 4.2e6 / 2.8e6 / 2.5e6 | |
| efficiency table fixed (~0.1–0.5) | 0.87 / 1.15 / 1.17 | 0.90 / 0.94 / 1.1 | |
| efficiency table fixed (~2e-3) | 6.3 / 4.2 / 1.9 | 5.7 / 4.8 / 1.9 | |
| efficiency table fixed (~3e-6) | 360 / 275 | 240 / 380 | |
| efficiency table fixed (~1.5e-9) | 4.6e4 / 2.1e5 / 6.0e5 | 1.6e5 / 1.3e5 / 3.5e5 | |
| minimum occupancy fixed | 1.000 / 0.910 / 0.189 ("up to 81% empty") | 1.000 / 0.918 / 0.150 ("up to 85% empty") | |
| group weight maximum deviation | 7×10⁻¹⁵ | 7×10⁻¹⁵ | same |
| example (2 J_c0, 2.125 ns) | 5.8% rel. SE, 4.7×10⁸ vs 1.2×10¹⁵ | 5.5%, 4.2×10⁸ vs 1.2×10¹⁵ | |
| main "2.0–4.2×10⁶" | 2.0–4.2×10⁶ | **2.5–4.2×10⁶** | |

- Figures: `figures/Fig6_batched_stt_wer.png`, `figures/FigS11_wer_efficiency.png`. They were made only from the new CSVs. Only the input paths of the existing figure scripts were changed (`make_figures.py`).

## 3. What the bug did: the "time-step error" at 1.5 J_c0, Δt=1e-13 s (`wer/extra_i15.py`, `wer/excess_by_build.py` → `excess_i15_by_build.csv`, `excess_i15_builds.csv`)

The manuscript interpreted the tail excess in this case (2.8–4.9% at t≥3 ns, maximum |z| 3.36) as time-step error. To check this, additional 8-run sets with new seeds (seeds 5000–5007, 6000–6007) were run with the same setup (G=256×256, τ=25 ps) on three builds. The statistic is the mean over runs of (estimate/FP − 1) at t≥3 ns.

| Build (stride) | number of runs | mean excess ± SE | z against FP |
|---|---|---|---|
| 36b9c95 (1, manuscript bug): manuscript calib 8 + new seeds 16 | 24 | **+2.5 ± 1.1%** | +2.25 |
| 405189c (3): calib 8 + new seeds 8 | 16 | −0.9 ± 1.1% | −0.77 |
| **fdd90d9 (8)**: calib 8 + new seeds 16 | 24 | **−0.7 ± 1.1%** | −0.62 |

Mean excess per 8-run set:
- stride 1: +3.9% (manuscript), +2.2%, +1.3%
- stride 8: +0.6%, −2.3%, −0.4%

Interpretation of the results:
- stride 1 versus stride 8: Welch t = 2.04, p = 0.047.
- stride 3 versus stride 8: p = 0.91.

Conclusions:
1. The bug (stride 1) appears to have produced a systematic excess of about **+2.5% (±1.1%)** in this case. The evidence is weak (p ≈ 0.05).
2. The 3.9% (maximum 4.9%) of the manuscript is that effect plus statistical fluctuation.
3. After the fix, the result agrees with FP at the 1% level even at Δt=1e-13 s.
4. The manuscript's statement "Δt=1e-13 s gives a 4.9% error, which is a time-step error of the dynamics, so long pulses need a small Δt" therefore has **no basis.** No time-step error was detected.

## 4. NB32 mesh study (`run_mesh.py`, `analyze_mesh.py` → `mesh_psw.csv`, `mesh_t0.csv`, `mesh_summary.csv/.json`, `mesh_point_compare.csv`, `mtj_mesh_cache_regen.json`)

The setup is the same as `stt_regen_20261201/`: 80×80×1.5 nm CoFeB, 300 K, 2 ns window, switching = ⟨m_z⟩(2 ns) < −0.5, `BatchedLLGGPU` + `enable_demag`, an independent seed per point (`1000·n + 10·j + dt_code`), R = 256 (128 only for 64×64 dt/2).

- **dt rule**: dt = 5e-14 s·(dx/2.5 nm)², capped at 2e-13 s → 8·16: 2e-13, 32: 5e-14, 64: 1.25e-14 s.
- **Runs**: 8, 16, 32 and 64 dt/2 on ubuntu94 (RTX 2060), 64 rule dt on ubuntu98 (RTX 3070 Ti). All sweep records are fdd90d9 (checked by `verify_tables.py`). Logs: `logs/queue94a.log`, `logs/queue94b.log`, `logs/queue98.log`.
- **Number of points**: 8 and 16 have J 0.20–0.34 (15 points, for the dt rule, dt/2 and dt/4), 32 has 0.20–0.29 (10 points; dt/2 0.22–0.26, dt/4 0.23 and 0.24), 64 has 0.21–0.27 (7 points; dt/2 0.22–0.25, R=128).

### J(P_sw=0.5) [10¹² A m⁻²], probit MLE, 95% parametric bootstrap CI

| Mesh (cell) | Manuscript (linear, N) | Recomputed before the fix 36b9c95 (probit) | **fdd90d9 rule dt** | dt/2 | dt/4 |
|---|---|---|---|---|---|
| 8×8 (10 nm) | 0.299 (96) | 0.2986 | **0.2976 [0.2968, 0.2984]** | 0.2978 | 0.2986 |
| 16×16 (5 nm) | 0.259 (96) | 0.2617 | **0.2605 [0.2596, 0.2615]** | 0.2633 [0.2623, 0.2643] ⚠ | 0.2605 |
| 32×32 (2.5 nm) | 0.242 (64) | 0.2427 | **0.2435 [0.2425, 0.2445]** | 0.2431 | — |
| 64×64 (1.25 nm) | 0.237 (24) | 0.2408 | **0.2359 [0.2350, 0.2369]** | 0.2359 [0.2345, 0.2372] | — |

- The linear-interpolation values agree with the probit to within 0.001 (8: 0.2967, 16: 0.2610, 32: 0.2440, 64: 0.2362).
- **Decreases**: 10→5 nm −12.5%, **5→2.5 nm −6.5%**, **2.5→1.25 nm −3.1%**. In both cases the CIs do not overlap. The 300 K threshold did not converge even at 1.25 nm (the decrease is about halved with each refinement).
- **64×64 dt/2 check (agrees with the value specified in the manuscript)**: at J = 0.22/0.23/0.24/0.25, dt/2 gives 8/128, 36/128, 85/128, 116/128 versus rule dt 19/256, 71/256, 163/256, 235/256. Per-point |z| ≤ 0.53. J50 is the same, 0.2359.
- **Difference from before the fix**: before the fix (36b9c95), 64×64 J=0.23 had a large dt sensitivity, 68/256 (0.27) at rule dt versus 65/128 (0.51) at dt/2 (stt_regen README §3). After the fix it is 71/256 (0.28) versus 36/128 (0.28). The **dt sensitivity of 64×64 was therefore due to the RNG bug**. Both 32 and 64 are unchanged at dt/2 to within 0.2%.
- ⚠ **Unresolved outlier**: only the 16×16 dt = 1e-13 (dt/2) sweep gives 0.2633, which is 1.1% higher than 0.2605 of the rule dt (2e-13) and dt/4 (5e-14). The per-point χ² is 28.6 (7 points) against rule dt and 30.6 (9 points) against dt/4, p < 0.001. The rule dt and dt/4 agree with each other (χ² 8.6/9). It is not monotonic in dt, so it does not look like a time-step error. Same host, commit and build, and the seeds also differ. The pre-fix data showed no such difference (0.2617/0.2618/0.2617). The cause was not found, so the manuscript SI gives an additional uncertainty of 1.1% for the 5 nm value.
- **Independent-seed repeat (2026-12-04, `_s2`)**: the 16×16 rule dt (2e-13) and dt/2 (1e-13) were rerun on ubuntu94 (RTX 2060, fdd90d9) with the same 15 currents and 256 trials but only the seed changed (`RUN_TAG=_s2`, `SEED_OFFSET=500000` → seed = original seed + 500000). Log `logs/seed2_n16.log`, records `out/mesh/sweep_n16_dt*_s2.json`. `analyze_mesh.py` adds them to `mesh_summary.csv/.json` as `repeat_s2` rows (computed at the very end so that the bootstrap random-number order of the existing rows does not change; it was confirmed that the values of existing rows did not change).
  | dt | first run (seed) | repeat `_s2` |
  |---|---|---|
  | 2e-13 (rule) | 0.2605 [0.2596, 0.2615] | **0.2605 [0.2595, 0.2615]** |
  | 1e-13 (dt/2) | 0.2633 [0.2623, 0.2643] | **0.2620 [0.2610, 0.2630]** |
  | 5e-14 (dt/4) | 0.2605 | — |
  - The rule dt agrees to four digits. The dt/2 is again higher than the rule dt in the repeat (+0.6%, about 2.1σ by the Fisher SE). The per-point χ² within the repeat (dt/2 against rule dt) is 7.1 (9 points), not significant point by point. The two dt/2 runs differ from each other by 0.0013 (about 1.8σ), with a per-point χ² of 13.5 (9 points). The two rule-dt runs have a per-point χ² of 7.1 (8 points) between them.
  - Conclusion: the dt/2 offset is reproduced with new seeds, but its size became smaller (1.1% → 0.6%), and it is not monotonic in dt (dt/4 equals the rule dt), so it is not interpreted as a time-step error. The cause is unidentified. The repeat result was added to the SI, and the additional uncertainty was kept at the larger value (1.1%) (not reduced below the data). `verify_tables.py` §4b checks this.

### T=0, "3 ns window switching current" (`mesh_t0.csv`)

| | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| Manuscript | 0.347 | 0.246 | 0.244 | 0.244 |
| New value (dt rule) | 0.340 | 0.246 | 0.240 (0.24025) | 0.242 (36b9c95 reused) |

- 8, 16 and 32 were rerun with fdd90d9 as a check. T=0 does not depend on noise, so the stt_regen records were reused for 64×64.
- Resolution: a coarse grid of 0.005×10¹² followed by a fine grid of 21 points → 2.5×10⁸ A m⁻².
- 8×8 is 40% higher than 64×64 (manuscript "42%"). On the 8×8 coarse grid, 3 points above the threshold were non-monotonic (`nonmonotone_coarse_above` = 3).
- **Definition change**: this value is not the instability current but "the minimum current that switches within 3 ns from a 2% tilt". For the 30 ns window it is 0.1575 for both 16 and 32, which agrees with the analytic macrospin J_c0 = 0.155 (analytic value for the 30 ns window 0.159) (`stt_regen_20261201/jc0_window.csv`, T=0). The manuscript and SI were corrected to this definition.
- J50/J_3ns: 8×8 0.875 (below), 16×16 1.059 (above), 32×32 1.013, 64×64 0.975 → the statement in Fig. S10b that it "does not collapse" is kept.

### Figure

- `paper/figure/FigS10_mesh_convergence.png`: `paper/showcase/figure/make_mtj_mesh.py` (copy in `benchmarks/paper_figs/scirep/showcase/figure/`) reads `mtj_mesh_cache_rngfix.json` (= a copy of `mtj_mesh_cache_regen.json` in this folder). The normalization symbol in panel b was changed from J_c0 to J_3ns.

## 5. Batching accuracy (`psw_acc/psw_crosstalk.py`, `psw_acc/compare_psw.py` → `psw_acc_compare.csv`)

16×16 (5 nm cell) layer, 300 K, 2 ns, dt 1e-13, J = 2.5/2.6/2.7×10¹¹ A m⁻², 256 runs per point. All on ubuntu94 (RTX 2060), fdd90d9.

| Run | Manuscript P_sw | **fdd90d9 P_sw** | max\|z\| vs singles | max\|z\| vs mumax3 isolated |
|---|---|---|---|---|
| f64 batched (R=768) | 0.152/0.445/0.789 (RTX 3070 Ti) | **0.141/0.430/0.758** | 0.31 | 0.85 |
| f64 R=1 singles (768 runs) | 0.172/0.457/0.770 | **0.141/0.438/0.746** | — | 0.85 |
| f32 batched (R=768) | 0.172/0.500/0.785 | **0.152/0.410/0.746** | 0.63 | 0.81 |
| mumax3 isolated (96/point, unaffected) | 0.177/0.458/0.740 | same | | |

- \|z\| is the larger of the two definitions, pooled and unpooled. The old manuscript values mixed the two definitions (f64 vs mumax3 "0.96" is unpooled, f32 "0.97" is pooled).
- The manuscript claims both float32 and float64, so both were replaced with the new values: main "|z|≤0.81 in float32, |z|≤0.85 in float64", and all numbers in the SI text. The host of the f64 batched run was corrected from RTX 3070 Ti to RTX 2060.
- New versus old values: the largest change is for f32 at J=2.6, z = −2.04 (0.500 → 0.410).
- The mumax3 tiling (0.148/0.406/0.766, |z|≤1.57) and the stray-field numbers are mumax3 results and do not change.

## 6. layered S12 (`layered/psw_stats.py`, `psw_extra.py`, `psw_cubic.py`, `det_check.py`, `analyze.py` → `layered/psw_results.json`, `layered/results_table.md`, `layered/psw_layered_vs_uniform.png`, `layered/det_log.txt`)

12×12 nm², 3 nm perpendicular free layer, 300 K, demagnetizing field, STT, 1024 replicas/J (512 for dt/2·0.75 nm×4), 7 currents, P_sw(0.3 ns). ubuntu94, fdd90d9.

| Comparison (χ², 7 dof) | Manuscript (before the fix) | **fdd90d9** |
|---|---|---|
| layered (1,2) vs uniform 1.5 nm×2 | 1.7 (p=0.97) | **3.4 (p=0.85)** |
| layered (1,2) vs uniform 1 nm×3 | **67 (p=6×10⁻¹²)** | **5.4 (p=0.61)** |
| uniform 1 nm×3 vs 0.5 nm×6 | 475 | 9.9 (p=0.19) |
| uniform 3 nm×1 vs 1.5 nm×2 | 55 | 7.2 (p=0.41) |
| dt/2 check (uniform 1×3 / layered) | p 0.53 / 0.59 | p 0.96 / 0.98 |

- **probit width (ln J)**: manuscript "0.29 (1 layer) → 0.72 (6 layers), increasing" → new values **0.242–0.255**, 1 layer 0.254, 6 layers 0.254. **The dependence on the number of layers has disappeared.**
- **The conclusion was reversed**: the manuscript statement "the uniform grid does not converge in dz, and layered and 1 nm×3 differ (χ²=67)" was **a product of the RNG bug**. After the fix, all grids are statistically the same. The SI S12 "Finite temperature" paragraph was fully rewritten, stating that the pre-fix result was due to the generator.
- Layered = uniform determinism with the same seed: maximum difference per cell after 300 K, 0.3 ns is **2.36×10⁻¹³** (manuscript 3.6×10⁻¹³, different build), P_sw 0.562 = 0.562.
- For reference (not used in the manuscript): uniform 1 nm×3 vs cubic 1 nm cells (12×12×3, 3 points) χ² 8.4 (3 dof, p=0.039).
- The thermal-equilibrium table (`eq_results.json`, ⟨m⊥²⟩) was not rerun in this folder. It is not used in the manuscript.

## 7. F2 demo (`f2/run_demo.py`, `f2/make_fig.py` → `f2/psw_macrospin.csv`, `f2/psw_mtj16.csv`; not used in the manuscript)

- P_sw(J) of the macrospin (`BatchedMacrospinGPU`, 5000 trials/point, 51 rows) and mtj16 (`BatchedLLGGPU` 16×16, 64 trials/point, 22 rows), per case (thermal only / thermal + device dispersion 5% / macrospin 15%), Wilson 95% CI. ubuntu94, fdd90d9.
- `verify_tables.py`: P_sw = n_sw/n in all rows.
- **Error at the end of the run**: both engines stopped with `NameError: name 'ROOT' is not defined` at the line that writes the metadata JSON after the CSV (`logs/queue94b.log`). `psw_*_meta.json` therefore do not exist. The provenance is the same build as the other records of the same queue (fdd90d9, ubuntu94).
- Fix (2026-12-04): `module=str(ROOT)` → `module=str(getattr(mm, "__file__", os.environ["CSD_PY"]))`. It was not rerun.
- It is not used in the manuscript, so there is no change to the manuscript.

## 8. Numbers originating from DepondtMertensGPU (`logs/dm_tests_fdd90d9_local5060ti.txt`)

The ubuntu94/98 logs (`logs/rng_tests_fdd90d9_*.txt`) contain only `[rng]` tests, so to check DM1 and DM2 the `[depondt],[layered]` tests were run with the local Windows GPU build (`build/windows-msvc-cuda`, built 2026-12-02 01:32, after the `kPhiloxStepStride = 8` fix in `gpu_rng.hpp` at 01:30, HEAD fdd90d9) (RTX 5060 Ti, GPU 0%, short functional run). 19 test cases, 53 assertions all passed.

| # | Manuscript | fdd90d9 | Verdict |
|---|---|---|---|
| DM1 | \|⟨m_z⟩−L(3)\| ≤ 0.06 (CPU Heun + single DM) | DM: ⟨m_z⟩ = 0.6647, L(3) = 0.6716, difference 0.0069 | sentence kept |
| DM2 | layer-wise thermal amplitude ratio 1.70–1.71 (Heun, DM, batched) | Heun 1.7043, DM 1.7110, batched 1.7133 | 1.70–1.71 kept |

- "Thermal σ per layer 1.7307" in the SI table `tab:layered` is a CPU test and is not affected.
- `[rng]` test values (ubuntu98 log): max|corr| 0.0102/0.0091/0.0108, max|corr(sq)| 0.0110/0.0114/0.0101, var_x/var_z 0.998–1.003. Strictly, the "squared correlation ≤0.011" in §0 is 0.0114. The manuscript says "largest ... 0.011" (rounded to two digits).

## 10. NB31: spatially resolved free layer versus macrospin (`paper/showcase/figure/make_mtj_switching.py` → `mtj_switching_cache.json`)

- Recomputed on 2026-12-04 with the fdd90d9 build on the local RTX 5060 Ti (the cache has no provenance field). Previous cache: `paper/showcase/old/mtj_switching_cache_pre_rngfix_20261204.json`. Public copies: `benchmarks/paper_figs/scirep/showcase/figure/mtj_switching_cache.json`, `make_mtj_switching.py` (the SI cites this path).
- 16×16 (5 nm) layer (exchange + demag + STT + thermal noise) versus a single-cell macrospin of the whole layer (same K, **no demag/shape anisotropy**). Their respective T=0 J_c0 (2% tilt, 6 ns, resolution 0.01e12): 0.20e12 / 0.40e12 A/m². 300 K, 2 ns, dt 1e-13, J/J_c0 0.60–1.35 (0.05), 96 trials.
- P_mc: 0 up to 1.15, and 0.031/0.177/0.427/0.760 at 1.20/1.25/1.30/1.35. P_ma: 0 up to 1.00, and 0.125/0.479/0.792/0.896/0.969/1.0/1.0 at 1.05…1.35.
- probit (MLE, 2000 bootstrap): J50/J_c0 = 1.31 [1.30, 1.32] (resolved) versus 1.11 [1.11, 1.12] (macrospin); width σ = 0.058 versus 0.059 → **not broader** (the "broader" in the earlier manuscript sentence has no basis). The absolute J50 of the resolved layer, 0.262e12, agrees with the NB32 16×16 value 0.2605. The J_c0 resolution (5%/2.5%) is not included in the CI; since the true J_c0 is at or below the grid value, the ratio of the resolved layer is 1.31 or higher, and that of the macrospin is 1.11–1.14.
- Comparison with the previous cache: P_mc 0.198/0.448/0.792 → 0.177/0.427/0.760 etc.; the qualitative conclusion (the resolved layer needs a larger overdrive) is the same.
- `verify_tables.py` §10 checks this.

## Verification (`verify_tables.py` → `verify_tables.csv`)

- §1–10 (including §4b) and the 207 numbers newly written in the manuscript were recomputed from the original records (JSON, per-run CSV) and compared as strings. The summary CSVs were not read as they are; the WER pooled ratios, z, dispersion and χ² were recomputed from the per-run `calib.csv`/`calibdt.csv`, and the probit J50 was refitted from the sweep JSON.
- Result: **207/207 agree** (2026-12-04, after adding the §4b 16×16 independent-seed repeat and §10 NB31; the χ² mismatch caused during the addition by `idx` being overwritten by the `_s2` records was resolved by making `idx` and `chi_dt` use only the first run; the NB31 width 0.0585 is written as 0.058). Mismatches from the first run and how they were handled:
  - Last value of the §1 dt subset: the "0.812" in the README is 0.8115 rounded up (rounding to 3 digits gives 0.811). The table was corrected to 0.8115.
  - The rest were problems on the verification script side (1.5 J_c0 dt=5e-14 is in `calibdt.csv`) or the first input of newly computed values.
- Run: `D:/anaconda3/python.exe verify_tables.py` (numpy in the repository `.venv` is broken).

## 9. Proposed sentence replacements for the manuscript (applied 2026-12-04)

### Confirmed parts

- **main l.446 Fig. 6 caption and l.460**: "$\chi^2=21$ for 26 points" → "$\chi^2=22$ for 26 points". Keep "$J/J_{c0}=1.037$ simulated versus 1.038 exact".
- **main l.481**: "($|z|\leq2.14$)" → "($|z|\leq2.51$)"
- **main l.483–486**: delete the following sentence.
  > "This requires a small enough time step: at $1.5\,J_{c0}$ the 2.1\% holds with $\Delta t=5\times10^{-14}$\,s, whereas $10^{-13}$\,s (used at 2 and $3\,J_{c0}$) gives deviations up to 4.9\% (Methods)."

  Write the following instead.
  > "The $1.5\,J_{c0}$ runs use $\Delta t=5\times10^{-14}$\,s; with $10^{-13}$\,s they agree with Fokker--Planck as well (ratio 0.992--1.018)."
- **main l.486–487**: "$2.0\times10^{6}$--$4.2\times10^{6}$" → "$2.5\times10^{6}$--$4.2\times10^{6}$"
- **Methods l.818**: "(run-to-run spread 0.45--1.34 times the reported standard error)" → "0.66--1.58"
- **Methods l.825–828**: change the following part.
  > "Pooled, it also agrees with Fokker--Planck at $2\,J_{c0}$ (ratio 0.969--1.150) but scatters more in the tail, and at $3\,J_{c0}$ up to 81\% of its slots stay empty"

  → change it to the following.
  > "Pooled over eight runs at $2\,J_{c0}$ it agrees with Fokker--Planck down to $\sim10^{-6}$ but falls below it in the far tail (ratio 0.77--1.00, $|z|\leq3.6$), consistent with the skewed group estimates of this estimator, and at $3\,J_{c0}$ up to 85\% of its slots stay empty"
- **Methods l.831–838**: change the following part.
  > "With $\Delta t=10^{-13}$\,s the $1.5\,J_{c0}$ estimates exceed this reference by 3.5--4.9\% below $10^{-7}$ … so it is time-step error of the dynamics and long pulses need the smaller step; adaptive time stepping … is an alternative we have not implemented for the batched engine."

  → change it to the following.
  > "At $1.5\,J_{c0}$ the estimates agree with this reference with both $\Delta t=10^{-13}$\,s (ratio 0.992--1.018) and $5\times10^{-14}$\,s (0.988--1.014). An earlier version of the batched engines (v1.1.1 before the erratum in the release notes) overlapped consecutive Philox noise draws, which correlated the $x$ and $z$ thermal-field components four steps apart; with it the $\Delta t=10^{-13}$\,s estimates at $1.5\,J_{c0}$ exceeded the reference by $2.5\pm1.1$\% at pulses $\geq3$\,ns (24 runs), which disappeared after the fix (24 runs: $-0.7\pm1.1$\%). All finite-temperature batched results in this paper were recomputed with the corrected generator."

  We recommend also adding the same content briefly after the Philox sentence in Methods "Replica batching".
- **SI S11 Statistics**: "0.45--1.34" → "0.66--1.58", "$\chi^2$ … 0.3--15.3" → "1.5--17.2"
- **SI S11 Reference**: "At $i=2$ and 3 the pooled tail estimates lie up to 1.6\% below this reference, within … ($|z|\leq0.90$)" → "up to 2.1\% below … ($|z|\leq0.77$)"
- **SI Table `tab:werval`**:
  - (a) 0.955--1.033 / 2.14 → 0.990--1.042 / 2.51; 0.938--1.055 / 2.08 → 0.946--1.053 / 1.79; 0.780--0.940 / 17.8 → 0.818--0.935 / 21.1
  - Caption "$|z|\leq0.96$" → "1.73"
  - (b) change the rows in order:
    - 0.993--1.021 / 1.42 / 0.78--1.34 → 0.988--1.014 / 0.74 / 0.88--1.43
    - 1.005--1.049 / 3.36 / 0.64--1.11 → 0.992--1.018 / 1.46 / 0.67--1.31
    - 0.984--1.004 / 0.90 / 0.60--1.17 → 0.991--1.009 / 1.04 / 0.66--1.39
    - 0.985--1.004 / 0.64 / 0.45--1.02 → 0.979--1.009 / 0.77 / 0.85--1.58
    - fixed 0.969--1.150 / 1.91 / 0.53--1.27 → 0.766--1.000 / 3.58 / 0.71--1.64
- **SI S11 fixed-threshold paragraph**: "6--22\% … $z$ down to $-17.8$" → "6--18\% … $-21.1$"
- **SI S11 "Time step" paragraph**: replace the whole paragraph with the following.
  > "With the corrected noise generator the pooled WE estimate at $i=1.5$ agrees with Fokker--Planck at both $\Delta t=10^{-13}$\,s (0.992--1.018, $|z|\leq1.46$) and $5\times10^{-14}$\,s (0.988--1.014); at $i=2$ single runs at the two steps agree within $1.5\sigma$. The 2.8--4.9\% excess reported in the first version came from the overlapping noise draws (erratum), not from the time step."
- **SI Table `tab:wereff`**: replace with the new values of §2. Occupancy "1.000 / 0.910 / 0.189" → "1.000 / 0.918 / 0.150". In the text "0.189" → "0.150".
- **SI S11 Efficiency**: "5.8\%" → "5.5\%", "$4.7\times10^{8}$" → "$4.2\times10^{8}$"
- **SI Fig. S11 caption (c)**: keep the content. Only the fact that both Δt values lie near 1 changes.
- **Data availability**: change the data paths for Fig. 6 and S11 to `benchmarks/rng_fix_recompute_20261202/` (out/, wer/results/).
