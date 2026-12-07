*(English translation; the original Korean text is in README.ko.md.)*

# Regeneration of the STT results (2026-12-01 to 02), including provenance records

Following points C2 and M3 of the independent review (`paper/review/independent_review_20261201.md`), the spin-torque (STT) dependent numbers of the manuscript were recomputed with the current merged code. Every record carries its provenance. The manuscript was not modified, and nothing was committed.

## 0. Provenance

- **Source**: `git archive` HEAD `36b9c95804ef958c1e0a0f20efabcde1fdd3e7e9` (branch `fix/stt-gilbert-ll`, v1.1.1).
  - The commit of the archive was checked on both hosts with `git get-tar-commit-id` and also recorded in `SOURCE_COMMIT` of the unpacked tree.
- **Build**: built freshly on each host (`_micromag` target only).
  - ubuntu98: RTX 3070 Ti (sm_86), driver 580.178.04, nvcc 12.6 from conda `csdb`. Builds are f64 and f32.
  - ubuntu94: RTX 2060 (sm_75), driver 595.99.02, nvcc 13.3. Builds are cuFFT f64/f32 and VkFFT f64/f32.
  - Building VkFFT on Linux required two more include paths (`logs/ubuntu94_build.log`).
- **Record fields**: every JSON record has `provenance` (`prov.py`). It contains the following items.
  - `source_commit`, `micromag_version` (= 1.1.1), `micromag_version_in_source`, `micromag_file`, `build_cache` (FLOAT32/VKFFT/ARCH)
  - `host`, `gpu` (name, driver, memory), `nvcc`, `cuda_driver_version`, `date_utc`
  - GPU utilization and other processes at run time. Both GPUs were shared with AMR jobs from other sessions. These were functional runs, so no bench lock was taken, and `bench_guard status` at start showed no lock.
  - Parameters, seed, dt, N.
- **Version check**: `prov.py` aborts the run if `mm.__version__` differs from `__version__` in the source (prevents stale builds).

### Cause of the version string "0.1.0"

- `__version__` in `python/micromag/__init__.py` was `"0.1.0"` in every commit before 7651f29. It changed to 1.1.0 in 7651f29 and to 1.1.1 in 3361fb6.
- CMake copies the package directory only in the **POST_BUILD** step of `_micromag` (`CMakeLists.txt` l.465). If the `.pyd` is not relinked, the `__init__.py` in the build directory therefore stays at the old version.
- The local `build/linux-gcc` and `build/relarch` are still at 0.1.0.
- The 0.1.0 in `stt_fp_compare.json` (11-28 00:37) is due to this stale copy. A rerun with the same seed gives a result that is **bitwise identical**, so the physics was that of the post-fix code (§1).
- Recommendation: move the copy to a custom target that always runs (or to the configure step). The code was not changed.

## 1. Fig. 6a: P_sw and the Fokker–Planck comparison (`run_fp.py`, `out/stt_fp_compare.json`)

Parameters, seed, dt and N (2000 per point, 26 points) are the same as the original. Environment: ubuntu94, RTX 2060, 2026-12-01 03:48 UTC.

| Item | Manuscript / existing record | Regenerated |
|---|---|---|
| χ² (26 points) | 21.0 (21.018365550) | 21.0 (21.018365550) |
| i(P=0.5) sim / FP | 1.037 / 1.038 | 1.0370 / 1.0383 |
| T=0 threshold (2% tilt, 100 ns) | 1.002 J_c0 | 1.002 J_c0 |
| J_c0 (analytic) | 1.215×10¹² | 1.21541×10¹² |
| dt=2e-14 subset P_sim | 0.063/0.192/0.357/0.585/0.846 | same |
| micromag_version | **0.1.0 (wrong)** | 1.1.1 |

- The 26 P_sim points agree with the existing Windows result with **max |ΔP| = 0**. Thanks to Philox determinism, they were reproduced bitwise on a different OS and GPU.
- **No change to the manuscript text is needed** (the numbers are identical). Only the record needs to be replaced.
- Figure: `figures/Fig6_batched_stt_wer.png`. Only panel a uses the new record; b and c are the existing `wer_splitting` data.
- However, the RNG problem in §5 may also apply to this result.

## 2. SP#5 and Walker breakdown

All were recomputed because the records were made **before** the commit time of 7651f29 (11-27 10:21, 11:16).

### SP#5 (`run_sp5.py`, `out/sp5/`)

| | Manuscript | Regenerated (ubuntu94) |
|---|---|---|
| f64 core position at 8 ns | (−1.13, −14.51) nm | (−1.1295, −14.5059) |
| f32 core position at 8 ns | (−1.13, −14.51) nm | (−1.1297, −14.5062) |

- All 401 trajectory points agree with the existing `benchmarks/sp5/core_*.txt` to within 1×10⁻⁴ nm at most.
- Figure: `figures/sp5_core.png`.

### Walker breakdown (`run_walker.py`, `out/walker/cs_velocities_multifft.json`)

- 4 builds (cuFFT/VkFFT × f64/f32) × 24 points were run.
- Maximum relative difference from the existing values: f64 3.7×10⁻⁷, f32 5×10⁻⁵.
- J_W = 3.00×10¹² A m⁻² is the same.
- Figure: `figures/walker_cs_vs_mx3.png`.

→ Both records were indeed computed with the post-fix physics. The manuscript numbers do not change. We recommend replacing the records with the versions with provenance in this directory.

## 3. Recomputation of the NB32 mesh study (`run_mesh.py`, `analyze_mesh.py`)

### Setup

- **dt rule**: `dt = 5e-14 s · (dx/2.5 nm)²`, capped at 2e-13 s.
  - 10 nm → 2e-13 (cap; 8e-13 with dx²)
  - 5 nm → 2e-13, 2.5 nm → 5e-14, 1.25 nm → 1.25e-14
  - The 5→2.5→1.25 nm range is therefore exactly proportional to dx².
- **Samples**: R = **256** trials/point on all meshes. The seed is independent for each point (`1000·n + 10·j + dt_code`).
- **J grid**: run on the common absolute grid 0.200…0.340×10¹² (spacing 0.010).
  - 8, 16: all 15 points
  - 32: 0.20–0.29
  - 64: 0.22–0.26 (5 points; 0.21 and 0.27 were not run, for the reason below)
- **Estimators**: probit MLE with a parametric bootstrap 95% CI (2000 draws) and a profile CI. The linear-interpolation estimate and bootstrap CI used in the manuscript were also computed.

### J(P_sw=0.5) [10¹² A m⁻²], 300 K, 2 ns

| Mesh (cell) | Manuscript SI (linear, N) | NB32d (reference) | **New probit [95% CI]** | New linear [95% CI] |
|---|---|---|---|---|
| 8×8 (10 nm) | 0.299 [0.297, 0.301] (96) | 0.298 | **0.2986 [0.2977, 0.2994]** | 0.2980 [0.2970, 0.2993] |
| 16×16 (5 nm) | 0.259 [0.256, 0.262] (96) | 0.260 | **0.2617 [0.2607, 0.2626]** | 0.2620 [0.2603, 0.2634] |
| 32×32 (2.5 nm) | 0.242 [0.240, 0.245] (64) | 0.238 | **0.2427 [0.2417, 0.2438]** | 0.2426 [0.2405, 0.2441] |
| 64×64 (1.25 nm) | 0.237 [0.233, 0.240] (24) | 0.239 | **0.2408 [0.2394, 0.2424]**¹ | 0.2392 [0.2374, 0.2419] |

¹ The fit used 5 points of J 0.22–0.26 (P 0.15–0.81), so the tails are extrapolated.

- Reanalyzing the existing cache with the same probit gives 0.2588 / 0.2413 / 0.2404 (`mesh_summary.csv`). The linear-interpolation CI reproduces the SI values exactly.
- **5→2.5 nm**: −7.3% (probit), the CIs do not overlap (manuscript 6.7%).
- **2.5→1.25 nm**: −0.8% (probit) or −1.4% (linear), the CIs overlap (manuscript 2.2%).

### dt convergence check

| Mesh | dt rule | dt/2 | dt/4 |
|---|---|---|---|
| 8 (whole range) | 0.2986 | 0.2980 | 0.2978 |
| 16 (whole range) | 0.2617 | 0.2618 | 0.2617 |
| 32 (J50) | 0.2427 | 0.2428 | — |
| 32, P(0.23) | 42/256 | 39/256 | 55/256 |
| 32, P(0.24) | 110/256 | 102/256 | 102/256 |
| **64, P(0.23)** | **68/256 = 0.266** | **65/128 = 0.508** (z ≈ 4.6) | — |

- **Determinism across hosts**: for 64×64, J=0.23, rule dt, R=128 was rerun on ubuntu94 with the same seed as on 98 (`*_host94.json`). The final ⟨m_z⟩ of the first 128 replicas agreed to within 1.4×10⁻⁵ at most (31/128 versus 31/128). The difference from dt/2 is therefore not due to the host or the build.
- **T=0 deterministic dynamics**: for 64×64, t_sw(J) at dt=1.25e-14 and 6.25e-15 is **the same** within the 0.01 ns sampling (`out/jc0_dt/`). The dt sensitivity of 64×64 therefore comes from the **thermal-noise integration part**.
- Assuming the same width, J50 at dt/2 for 64×64 ≈ 0.230. This is **about −4.6%** below the rule dt, larger than the 2.5→1.25 nm difference (−0.8%).

### T=0, "3 ns window" threshold

| | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| Manuscript | 0.347 | 0.246 | 0.244 | 0.244 |
| New value (dt rule) | 0.340 | 0.246 | 0.2403 | 0.242 |

- For 32×32 the value differs although dt is the same as in the manuscript. This is because t_sw(J) near 3 ns is flat and non-monotonic (16×16: 0.205→4.45 ns, 0.21→5.0 ns). The "first J that switches" therefore depends on the grid placement. This quantity is not suitable as a convergence measure.

### Conclusion: "300 K convergence is not resolved" is still correct

- The reason has changed. The **time-step error at 1.25 nm itself** (about −4.6% at dt/2) is larger than the 2.5→1.25 nm difference (−0.8%).
- There is also the RNG problem of §5.
- The 1.25 nm value therefore could not even show dt convergence. The −7.3% decrease from 5→2.5 nm was separated from the dt error (both 5 and 2.5 nm are unchanged at dt/2).

### Run time and reason for stopping

- 64×64, R=256, rule dt: 5,400–7,700 s per point (3070 Ti, GPU shared with other sessions).
- 64×64 dt/2, R=128: 15,400 s (RTX 2060).
- 32×32: about 320 s per point. 16×16: about 15 s.
- After finding the problem in §5, the remaining 64×64 points (0.27, 0.21 at rule dt; 0.22, 0.24, 0.25 at dt/2) were **stopped**, because they would have to be recomputed after the fix (`queue98b.sh` and `queue94d.sh` were cancelled).

### Figure

- `figures/FigS10_mesh_convergence.png`: the existing `make_mtj_mesh.py` was run with only the input path changed.

## 4. Cause of the T=0 threshold 0.244 versus the analytic 0.155 (a factor of 1.6) (`analytic_jc0.py`, `run_jc0.py`, `make_jc0_fig.py`)

### Analytic value

- Conditions: Ms=1e6, Ku=1e6, α=0.02, P=0.5, Λ=1 (in the implemented formula ε = PΛ²/((Λ²+1)+(Λ²−1)m·p) = 0.25), d=1.5 nm.
- Aharoni demagnetizing factors of the 80×80×1.5 nm prism: N_zz=0.9438, N_xx=N_yy=0.0281.
- μ0H_k,eff = 2Ku/Ms − μ0(N_zz−N_xx)Ms = 0.849 T.
- J_c0 = αμ0H_k,eff·e·Ms·d/(ħε) = **0.1548×10¹²**.
  - For an infinite film (ΔN=1) it is 0.1355, and without shape anisotropy 0.3646.

### 1-cell simulation (BatchedLLGGPU, one cell of 80×80×1.5 nm + Newell demagnetizing field)

- Threshold: between 0.155 and 0.1575. Up to 200 ns, 0.155 did not switch, and 0.1575 switched at 43.9 ns.
- t_sw(J) agrees with the analytic formula. Analytic formula: dx/dt = αγ′μ0H_k(1−x²)(x−i), from a 2% tilt to m_z=−0.5.
  - Example: 4.35 versus 4.31 ns at J=0.20, and 1.60 versus 1.55 ns at 0.30 (0.05 ns sampling).
- → The STT prefactor (a_J, ε, LL conversion) and the demagnetizing field of BatchedLLGGPU are correct. **It is not a code problem.**

### Cause of the factor 1.6: mostly the "3 ns window"

- The "T=0 threshold" of NB32 is not the instability current. It is the **minimum current that switches within 3 ns from a 2% tilt**.
- The growth rate of the macrospin is αγ′μ0H_k(i−1) ≈ 3.0×10⁹(i−1) s⁻¹. To switch within 3 ns, **i = 1.444** is therefore needed (analytic). This is J = 0.2236, and the 1-cell simulation gives 0.225.
- Analytic values as a function of window length (simulation 1-cell / 16×16 / 32×32):

| Window | Analytic | 1-cell | 16×16 | 32×32 |
|---|---|---|---|---|
| 2 ns | 0.264 | — | — | — |
| 3 ns | 0.224 | 0.225 | 0.250 | 0.245 |
| 10 ns | 0.172 | 0.1725 | 0.170 | 0.170 |
| 30 ns | 0.159 | 0.160 | 0.1575 | 0.1575 |
| 100 ns | 0.156 | — | — | — |

### Summary

- The **long-time instability current** of multi-cell grids agrees with the analytic J_c0 (0.1575 for the 30 ns window, grid resolution 0.0025).
- 0.244/0.155 = 1.58 is the product of two factors.
  1. Finite-window (3 ns) effect ×1.44
  2. Nonuniform reversal at large amplitude being about 10–25% slower than the macrospin ×1.09 (`figures/jc0_tsw.png`)
- The 0.340 for 10 nm (8×8) is a result of slower reversal due to under-resolution.

## 5. ⚠ Suspected code problem (reported, not fixed): overlap of the thermal-noise RNG stream

- **Location**:
  - `BatchedLLGGPU` (`src/batched_llg_gpu.cu` `thermal_kernel`) and `BatchedMacrospinGPU` (`src/batched_macrospin_gpu.cu` l.124–147) use `philox_normal3(seed, subsequence, offset=step number)`.
  - That is, the **offset** of Philox `curand_init` is increased **by 1 per step**.
  - The offset is in units of 32-bit values. Three `curand_normal_double` draws, on the other hand, use 8 32-bit values (2 Box–Muller pairs).
- **Result**: the random-number ranges of consecutive steps overlap. As a result, **the H_x noise of step k+4 is exactly equal to the H_z noise of step k** (all cells and replicas).
- **Verification**: `rngtest.cu` and `logs/rngtest_output_ubuntu98.txt`. e0 at offset 4 equals e2 at offset 0 (0.372268871439).
- **Impact**:
  - The x and z components of the thermal field are fully correlated with a delay of 4 steps, so the noise is not white and isotropic (FDT).
  - Affected results: Fig. 6a and 6b,c (WER), S11, the P_sw of the batching comparison, Fig. S10.
  - For an axisymmetric macrospin (m≈z), H_z produces almost no torque, so the effect may be small. This does not contradict the agreement with FP at χ²=21/26.
  - The abnormal dt sensitivity of 64×64 (§3) may be related to this problem, but this is **not proven**.
- **Note**: the single-trajectory `DepondtMertensGPU` has a stride of 3 (`step*3`), so there is no exact duplication. The streams still overlap partially.
- **Recommendation**:
  - Use an offset stride ≥8 (e.g. `step*8`), or set the offset to 0 and put the step into the subsequence.
  - After the fix, recompute Fig. 6(a–c), S10 and the batching P_sw.
  - Add a regression test: cross-component lagged correlation of consecutive-step noise = 0.

## 6. Sentences and numbers that must change in the manuscript

### main.tex, Results paragraph "Batched ensembles also support a mesh-convergence study ..."

- "the $T=0$ instability current converges once the cell size drops below the exchange length ... (0.246, 0.244 and $0.244\times10^{12}$ ... ), whereas 10 nm cells ... give a value 42% high"
  - → These values are not instability currents. Change to "**switching current within a 3 ns window from a 2% tilt** (0.246, 0.240 and 0.242; 10 nm: 0.340, 40% high)".
  - Add "The long-window instability current agrees with the analytic macrospin $J_{c0}=0.155\times10^{12}$ (0.1575 at 16×16 and 32×32 within 30 ns)" (resolves review M3-3).
  - Alternatively, move this part to the SI.
- "is 0.259, 0.242 and $0.237\times10^{12}$ ... falls by 6.7% ... and by a further 2.2% ... within overlapping intervals"
  - → New values: **0.262, 0.243, 0.241** (probit, 256 trials/point, dt ∝ dx²). The decreases are **7.3%** (CIs do not overlap) and **0.8%** (CIs overlap).
  - If the linear interpolation is kept: 0.262 / 0.243 / 0.239, 7.4% / 1.4%.
  - The following must be added: "halving dt at 1.25 nm raises P_sw at J=0.23 from 0.27 to 0.51 (≈4.6% lower threshold), so the 1.25 nm value is not time-step converged although the T=0 dynamics are".
- "so convergence of the finite-temperature threshold is not resolved at this sample size"
  - → Keep the conclusion. Change the reason from "at this sample size" to "**time-step error at 1.25 nm larger than the 2.5→1.25 nm difference**".
- Data availability: "the mesh-convergence data of Supplementary Fig. S10" → point it to this directory (records with provenance).
- "Every spin-torque result ... was recomputed" → this is now supported by records with a commit hash. However, once §5 is resolved, Fig. 6 and S10 must be recomputed.

### supplementary.tex, paragraph "Mesh convergence of the STT switching threshold (NB32)" and the Fig. S10 caption

- Reflect the numbers above. Items to change:
  - "(resolved to 1%)"
  - "0.246, 0.244 and 0.244"
  - "0.347 ... 42% high"
  - "0.259 [0.256, 0.262], 0.242 [0.240, 0.245] and 0.237 [0.233, 0.240]"
  - "0.299 [0.297, 0.301]"
  - "(96, 64 and 24 trials per point ...)"
  - "6.7%", "2.2%"
- The new values are as follows.
  - 3-ns threshold: 0.246 / 0.240 / 0.242, 10 nm: 0.340
  - 300 K J50: 0.2617 [0.2607, 0.2626], 0.2427 [0.2417, 0.2438], 0.2408 [0.2394, 0.2424], 8×8: 0.2986 [0.2977, 0.2994]
  - 256 trials, dt ∝ dx² (5e-14·(dx/2.5 nm)², cap 2e-13)
  - Decreases: 7.3%, 0.8%
- Also change "0.259, 0.242 and 0.237" and "the last step, 2.2%" in the caption.
- Change the path `paper/showcase/figure/mtj_mesh_cache.json` to `benchmarks/stt_regen_20261201/mtj_mesh_cache_regen.json`.
- Sentences on Fig. 6a, SP#5 and Walker: **no change**.

## Files

- **Scripts**:
  - Runs: `prov.py`, `run_fp.py`, `run_sp5.py`, `walker_worker.py`, `run_walker.py`, `run_mesh.py`, `run_jc0.py`
  - Analysis and figures: `analytic_jc0.py`, `analyze_mesh.py`, `make_jc0_fig.py`, `make_figures.py`
  - Queues: `queue*.sh` (`queue98b.sh` and `queue94d.sh` were cancelled)
- **Records**: `out/`. All sweep JSONs contain the per-replica final ⟨m_z⟩.
- **CSV**: `mesh_psw.csv`, `mesh_t0.csv`, `mesh_summary.csv`/`.json`, `jc0_window.csv`
- **Figures**: `figures/` (`paper/figure/*` was not touched)
- **Logs**: `logs/`
