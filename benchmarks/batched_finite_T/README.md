# Finite-temperature results of the replica-batched engines

This folder holds the records, scripts and checks of the finite-temperature
results that the paper (Claude-SpinDynamics, Scientific Reports submission)
obtains with the replica-batched GPU engines `BatchedMacrospinGPU` and
`BatchedLLGGPU`:

| Paper item | Section here |
|---|---|
| Main Fig. 6a, Results (switching probability vs. Fokker–Planck) | 1 |
| Main Fig. 6b,c, Methods "Rare-event write-error rate", Supplementary Section S11 (Tables S11, S12, Fig. S11) | 2 |
| Supplementary Section S10 "Mesh convergence (NB32)", Fig. S10, main Results | 3 |
| Supplementary Section S10 batching accuracy and crosstalk, main Results | 4 |
| Supplementary Section S12 "Finite temperature" (layered grids) | 5 |
| Methods "Replica batching" and Supplementary Section S12: unit-test values | 6 |
| Supplementary Section S10 "Resolved free layer versus macrospin (NB31)" | 7 |

Every number of the paper that comes from these records is recomputed from the
raw records by `verify_tables.py` (section 9).

## 0. Source, builds and provenance

- **Source:** `git archive fdd90d9` (release v1.1.1 line; every thermal
  kernel advances the Philox offset by eight 32-bit outputs per step),
  unpacked on two Linux hosts. The commit is written to `SOURCE_COMMIT` in
  the source tree.
- **Builds:**
  - ubuntu94: RTX 2060 (sm_75), CUDA 13.3, float64 and float32 builds.
  - ubuntu98: RTX 3070 Ti (sm_86), driver 580.178, nvcc 12.6, float64 build.
  - Both with `-Dpybind11_DIR=$(python -m pybind11 --cmakedir) -DCMAKE_POLICY_VERSION_MINIMUM=3.5`.
- **`prov.py`** refuses to run unless `SOURCE_COMMIT` starts with fdd90d9,
  and stops if the imported `micromag.__version__` differs from the source.
  Every record stores commit, version, host, GPU and driver, nvcc, GPU
  utilization and other GPU processes at run time, date, parameters, seeds,
  time step and trial counts.
- **Random-stream tests** (`logs/rng_tests_fdd90d9_ubuntu94.txt`,
  `logs/rng_tests_fdd90d9_ubuntu98.txt`): the `[rng]` tests pass on both
  hosts (3 cases, 9 assertions); on ubuntu98 the largest linear correlation
  between thermal increments is 0.011, the largest squared correlation 0.0114,
  and var_x/var_z = 0.998–1.003.
- These are functional (not timed) runs; several queues shared the two GPUs
  (`queue94a.sh`, `queue94b.sh`, `queue98.sh`; logs in `logs/`).

## 1. Fig. 6a: switching probability vs. Fokker–Planck

`run_fp.py` (ubuntu98) → `out/stt_fp_compare.json`; summary `fp_summary.csv`.
Pt/Co macrospin, 26 currents, 2000 trials per current, Δt = 1e-13 s (subset
2e-14 s), seeds T0 = 1, sweep = 2024, dt check = 777.

| Quantity | Value |
|---|---|
| χ² (26 points) | 21.7 |
| J/J_c0 at P = 0.5, simulation [95% bootstrap CI] | 1.037 [1.034, 1.042] |
| J/J_c0 at P = 0.5, Fokker–Planck | 1.038 |
| T = 0 instability (2% tilt, 100 ns) | 1.002 J_c0 |
| Δt = 2e-14 s subset, P_sim at i = 0.90/0.96/1.00/1.06/1.14 | 0.063/0.194/0.348/0.593/0.8115 (max\|z\| vs FP 1.90) |

## 2. Write-error rate (Fig. 6b,c; Supplementary Section S11)

`wer/run_wer_splitting.py` (ubuntu98; stages `mc fp dt calib calibdt kill0`)
→ `wer/results/*.csv` (per-run, per-group `*_groups.npz`, provenance
`*_meta.json`). `wer/results/fpref.csv` is the Fokker–Planck reference
(`wer/fp_wer.py`; independent of random numbers). `wer/make_figures.py`
writes the summaries `wer/results/summary_{mc,calib,fp,dt}.csv` and diagnostic
plots. Groups G = 256, slots per group 256, τ = 25 ps. The WER stages were
run on ubuntu98 from `git archive f3dfc11` (micromag 1.3.2, in-bin parent
selection in `_we_resample`; NumPy 2.4.6). Each `*_groups.npz` holds one
entry per run (`<method>_i<i>_dt<dt>_s<seed>_{t,wer,occ}`; `wer` is the
256-group × t array), so the per-group estimates of every calibration run are kept.

| Quantity | Value |
|---|---|
| Weighted ensemble / direct MC (13 points) | 0.990–1.042, \|z\| ≤ 2.51 |
| Fixed threshold (discontinue at m_z ≤ −0.5) / MC | 0.946–1.053, \|z\| ≤ 1.79 |
| Fixed threshold (discontinue at m_z ≤ 0) / MC | 0.818–0.935 (6–18% low), z ≥ −21.1 |
| Direct MC vs Fokker–Planck | \|z\| ≤ 1.73 |
| Pooled/FP, WE 1.5 J_c0, Δt = 5e-14 s | 0.988–1.007, \|z\| ≤ 0.74 |
| Pooled/FP, WE 1.5 J_c0, Δt = 1e-13 s | 1.002–1.027, \|z\| ≤ 1.46 |
| Pooled/FP, WE 2 J_c0 | 0.978–1.009, \|z\| ≤ 1.04 |
| Pooled/FP, WE 3 J_c0 | 0.978–1.006, \|z\| ≤ 0.77 |
| Pooled/FP, fixed threshold 2 J_c0 | 0.766–1.000, \|z\| ≤ 3.58 |
| Run-to-run dispersion (WE) | 0.66–1.66 |
| χ² of 8 runs vs FP (WE, 8 dof) | 1.5–16.0 |
| Fig. 6 WE agreement with FP | within 2.2% down to 7.3e-11 |
| Tail (< 1e-6) at 2 and 3 J_c0 | up to 2.2% below FP, \|z\| ≤ 0.92 |
| Δt check at 2 J_c0 (1e-13 vs 5e-14 s) | within 1.5σ (max \|z\| 1.22) |
| Minimum occupancy, fixed threshold, i = 1.5/2/3 | 1.000/0.918/0.150 |
| Variance gain at WER 1.4–1.8e-9 (WE, single runs) | 2.0e6–5.1e6 |
| Group-weight conservation | 7e-15 |

Figures `figures/Fig6_batched_stt_wer.png` and `figures/FigS11_wer_efficiency.png`
are produced from these CSV files only (`make_figures.py`, which runs the
paper's figure script with inputs from this folder; the paper copy is
`paper/figure/make_f6_wer.py`).

## 3. NB32 mesh convergence (Supplementary Section S10, Fig. S10)

`run_mesh.py` → `out/mesh/*.json`; `analyze_mesh.py` → `mesh_psw.csv`,
`mesh_t0.csv`, `mesh_summary.csv/.json`, `mtj_mesh_cache_regen.json` (input of
`paper/showcase/figure/make_mtj_mesh.py`, copy in
`benchmarks/paper_figs/scirep/showcase/figure/`).

- 80×80×1.5 nm CoFeB layer, 300 K, 2 ns, switched = ⟨m_z⟩(2 ns) < −0.5,
  `BatchedLLGGPU` + `enable_demag`, independent seed per point
  (1000·n + 10·j + dt code), 256 trials per current (64×64 half step: 128).
- Time step 5e-14 s·(dx/2.5 nm)², capped at 2e-13 s: 2e-13 (8, 16 cells),
  5e-14 (32), 1.25e-14 s (64).
- Hosts: 8/16/32-cell meshes and the 64×64 half-step runs on ubuntu94; 64×64
  rule-step runs on ubuntu98. The T = 0 64×64 3-ns record is read from
  `benchmarks/stt_regen_20261201/out/mesh/` (T = 0 uses no noise).

J(P_sw = 0.5) [1e12 A m⁻²], probit maximum likelihood, 95% parametric bootstrap:

| Mesh (cell) | Rule Δt | Half Δt | Quarter Δt |
|---|---|---|---|
| 8×8 (10 nm) | 0.2976 [0.2968, 0.2984] | 0.2978 | 0.2986 |
| 16×16 (5 nm) | 0.2605 [0.2596, 0.2615] | 0.2633 [0.2623, 0.2643] | 0.2605 |
| 32×32 (2.5 nm) | 0.2435 [0.2425, 0.2445] | 0.2431 | — |
| 64×64 (1.25 nm) | 0.2359 [0.2350, 0.2369] | 0.2359 [0.2345, 0.2372] | — |

- Changes: 10→5 nm −12.5%, 5→2.5 nm −6.5%, 2.5→1.25 nm −3.1%; the 300 K
  threshold is not converged at 1.25 nm. Linear interpolation agrees with the
  probit values within 0.001.
- 64×64 half-step check at J = 0.22/0.23/0.24/0.25: 8/128, 36/128, 85/128,
  116/128 against 19/256, 71/256, 163/256, 235/256 at the rule step (per-point
  \|z\| ≤ 0.53).
- 16×16 half step: 0.2633, 1.1% above the rule and quarter steps (χ² 29 over
  7 currents and 31 over 9). An independent-seed repeat (`RUN_TAG=_s2`,
  seed + 500000; records `out/mesh/*_s2.json`, rows `repeat_s2` of
  `mesh_summary.csv`, log `logs/seed2_n16.log`) gives 0.2605 [0.2595, 0.2615]
  at the rule step and 0.2620 [0.2610, 0.2630] at the half step (+0.6%, about
  2σ). The offset is not monotonic in Δt and its origin is not identified; the
  paper counts 1.1% as an additional uncertainty of the 5 nm value.
- T = 0 smallest current that switches within 3 ns from a 2% tilt
  (`mesh_t0.csv`, resolution 2.5e8 A m⁻²): 0.340/0.246/0.240/0.242 ×1e12 for
  8/16/32/64 cells (8×8 is 40% above 64×64). With a 30 ns window the 16 and 32
  meshes switch from 0.1575e12, next to the analytic macrospin J_c0 = 0.155e12
  (`benchmarks/stt_regen_20261201/jc0_window.csv`).

## 4. Batching accuracy and crosstalk (Supplementary Section S10)

`psw_acc/psw_crosstalk.py` (ubuntu94) → `out/psw_acc/psw_csd_*.json`.
16×16 layer (5 nm cells), 300 K, 2 ns, Δt = 1e-13 s, J = 2.5/2.6/2.7e11 A m⁻²,
256 trials per current. The mumax3 references (isolated and tiled) are in
`benchmarks/batching_fair/results/`.

| Run | P_sw | max\|z\| vs singles | max\|z\| vs isolated mumax3 |
|---|---|---|---|
| float64 batched (R = 768) | 0.141/0.430/0.758 | 0.31 | 0.85 |
| float64 single-replica runs (768) | 0.141/0.438/0.746 | — | 0.85 |
| float32 batched (R = 768) | 0.152/0.410/0.746 | 0.63 | 0.81 |
| mumax3 isolated (96 per current) | 0.177/0.458/0.740 | | |

\|z\| is the larger of the pooled and unpooled two-proportion statistics.

## 5. Layered grids at 300 K (Supplementary Section S12)

`layered/psw_stats.py`, `psw_extra.py`, `psw_cubic.py`, `det_check.py`,
`analyze.py` (ubuntu94) → `layered/psw_results.json`,
`layered/results_table.md`, `layered/psw_layered_vs_uniform.png`,
`layered/det_log.txt`. 12×12 nm², 3 nm perpendicular free layer,
demagnetization, STT, 1024 replicas per current (512 for half step and
0.75 nm × 4), seven currents, P_sw at 0.3 ns.

| Comparison (χ², 7 dof) | Value |
|---|---|
| layered (1,2) vs uniform 1.5 nm × 2 | 3.4 (p = 0.85) |
| layered (1,2) vs uniform 1 nm × 3 | 5.4 (p = 0.61) |
| uniform 1 nm × 3 vs 0.5 nm × 6 | 9.9 (p = 0.19) |
| uniform 3 nm × 1 vs 1.5 nm × 2 | 7.2 (p = 0.41) |
| half-step checks (uniform 1 × 3 / layered) | p = 0.96 / 0.98 |

Probit width in ln J: 0.242–0.255 for one to six uniform layers. Same-seed
layered vs uniform run (all thicknesses equal to one unit in the last place):
maximum difference 2.4e-13 per cell after 0.3 ns at 300 K.

## 6. Unit-test values quoted in the paper (`logs/dm_tests_fdd90d9_local5060ti.txt`)

`[depondt],[layered]` GPU tests of a local Windows build at fdd90d9 (RTX 5060
Ti; 19 test cases, 53 assertions, all pass):

- Langevin equilibrium (single-trajectory `DepondtMertensGPU`):
  ⟨m_z⟩ = 0.6647 vs L(3) = 0.6716, difference 0.007 (test tolerance 0.06).
- Per-layer thermal amplitude ratio (Heun, Depondt–Mertens, batched): 1.7043,
  1.7110, 1.7133, i.e. 1.70–1.71.

## 7. NB31: resolved free layer vs. macrospin (Supplementary Section S10)

Records and scripts are in `benchmarks/paper_figs/scirep/showcase/figure/`:
`make_mtj_switching.py` (simulation, local RTX 5060 Ti, build at fdd90d9) →
`mtj_switching_cache.json`; `nb31_probit.py` → `nb31_probit.json` (probit fits,
2000-resample parametric bootstrap).

- 16×16 layer (exchange, demagnetization, STT, thermal noise) vs whole-layer
  macrospin with shape anisotropy, K_eff = K_u − (μ0 M_s²/2)(N_z − N_x) =
  0.4247 MJ m⁻³, prism factors N = (0.02810, 0.02810, 0.94379).
- Own T = 0 switching currents (2% tilt, 6 ns, grid 0.01e12): 0.20e12
  (resolved) and 0.19e12 A m⁻² (macrospin).
- 300 K, 2 ns, Δt = 1e-13 s, J/J_c0 = 0.60–1.35 in steps of 0.05, 96 trials:
  resolved 0 up to 1.15, then 0.031/0.177/0.427/0.760; macrospin 0 up to 1.10,
  then 0.021/0.135/0.354/0.448/0.698.

| | Resolved | Macrospin |
|---|---|---|
| J50/J_c0 [95% CI] | 1.31 [1.30, 1.32] | 1.30 [1.29, 1.31] |
| σ/J_c0 [95% CI] | 0.058 [0.049, 0.069] | 0.085 [0.072, 0.099] |
| J50 [1e12 A m⁻²] | 0.262 [0.260, 0.264] | 0.247 [0.245, 0.250] |
| σ [1e12 A m⁻²] | 0.0117 | 0.0161 |

Difference in J50/J_c0: 0.007 [−0.009, 0.023]; the J_c0 grid alone allows the
ratios to be up to 5.3% (resolved) and 5.6% (macrospin) higher. Absolute J50
of the resolved layer is 5.9% [4.6, 7.1]% higher; width ratio macrospin /
resolved 1.45 [1.14, 1.85] in J/J_c0 and 1.38 [1.08, 1.75] in absolute current.

## 8. Device-variation demonstration (not used in the paper)

`f2/run_demo.py`, `f2/make_fig.py` → `f2/psw_macrospin.csv` (5000 trials per
point, 51 rows), `f2/psw_mtj16.csv` (64 trials per point, 22 rows); thermal
only, thermal + 5% device spread, macrospin 15%; Wilson 95% intervals
(ubuntu94, fdd90d9). The metadata JSON files were not written; the provenance
is that of the other records of `queue94b.sh`.

## 9. Verification (`verify_tables.py` → `verify_tables.csv`)

Recomputes every number above and every number of the paper taken from these
records from the raw records (sweep JSON, per-run CSV), not from the summary
files: WER pooled ratios, z, dispersion and χ² from `calib.csv`/`calibdt.csv`,
probit thresholds refitted from the sweep JSON, NB31 fits from the cache.
Run (no GPU, a few minutes): `D:/anaconda3/python.exe verify_tables.py`.
