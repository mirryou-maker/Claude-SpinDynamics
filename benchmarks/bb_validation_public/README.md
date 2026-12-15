# Barzilai-Borwein (BB) minimiser: validation summary

Public summary of the validation of Claude-SD `MinimizeBBGPU` / `minimize_bb` (v1.3.0) against mumax3
`Minimize()`. Four stages were run: B1 (step-by-step trace), B4 (a user test with a strip-remanence workflow),
B5 (user paths of the `.mx3` runner) and C9 (an NB26 skyrmion seed check). Accuracy and convergence are the
subject. Timings appear only where stated, as user-experience numbers, not as a formal benchmark.

Conventions: `gpu64` / `gpu32` = Claude-SD GPU build in float64 / float32; `cpu64` = Claude-SD CPU float64.
For every cross-code comparison the final states of both codes are evaluated with one Claude-SD function
(energy, max|m x H|), so the codes' own energy bookkeeping does not enter.

## B1: step-by-step trace against mumax3 `Minimize()`

Setup: Claude-SD v1.3.0 (GPU module built f64 and f32, nvcc 12.6, sm_86, RTX 3070 Ti) and mumax3 3.11.1
(CUDA 12.9 build). Three cases, defined once for both codes:

- `sp4`: 128x32x1 cells, 500x125x3 nm, Py, B = (1, 2, 0) mT, analytic S-like seed.
- `skx`: 64x64x1, 3 nm cells, Ms 580 kA/m, A 15 pJ/m, Ku 0.8 MJ/m^3 (z), Dind 3 mJ/m^2, Neel skyrmion seed.
- `vortex`: Py disk 200 nm x 10 nm, 64x64x1, circular geometry, vortex seed.

mumax3 was run with `MinimizerStop = 1e9` and `MinimizerSamples = N` so that exactly N steps are taken (N = 1..50,
each from the same seed). Claude-SD started from mumax3's saved N=0 state with `samples = N`. mumax3's step size
h_N was recovered by fitting the Cayley update to its own saved m and B_eff (fit residual <= 7e-7 RMS for N <= 12,
float32 level).

**Algorithm match.** The update form, the initial step (h = 1e-4 /T in mumax3, recovered 0.99998e-4, equal to
Claude-SD `h_init/mu0`), the alternation of BB1 on even and BB2 on odd local steps, and the sign convention of the
gradient change are reproduced. Applying Claude-SD's BB rule to mumax3's own snapshots matches mumax3's next step
to a median relative error of 4.8e-7 to 8.1e-6 (max 3.3e-5 to 1.6e-3); using the opposite parity gives a median
0.43 to 0.61 off. The same-parity rule wins at 18/18 steps in every case. Step 1 agrees to float32 round-off
(max |dm| 1.3e-7 to 1.4e-7). CPU float64 `minimize_bb` equals GPU f64 to <= 1.4e-10 at every snapshot.

**Where h and m differ, and why.** The demag field differs from mumax3's by 2.4e-4 to 7.9e-4 of max |B_eff| at the
seed (Newell closed form in Claude-SD vs mumax3's numerically integrated kernel); exchange, DMI and anisotropy agree
to <= 1.4e-7 of max |B_eff|. This sets per-cell |m_CSD - m_mumax3| at the 1e-4 level from N = 2 on:

| case | max rel. diff of h, N = 2-12 | N = 2-20 | demag field diff at seed (rel. to max B_eff) |
|---|---|---|---|
| sp4 | 1.6e-03 | 8.3e-03 | 7.9e-04 |
| skx | 1.8e-04 | 3.8e-03 | 2.9e-04 |
| vortex | 3.7e-04 | 1.5e-03 | 2.4e-04 |

A control run with mumax3 `DemagAccuracy = 12` (default 6) lowers the demag difference at the seed (skx 2.9e-4 to
1.4e-4, vortex 2.4e-4 to 8.4e-5, sp4 7.9e-4 to 6.5e-4) and the early Delta-m with it. Claude-SD f32 vs f64 (<= 1.5e-5
to N = 20) and CPU vs GPU f64 (<= 1e-10) are far below the demag effect, so neither precision nor the GPU path is the
limit. The BB iteration is non-monotone, so the difference grows where BB takes large steps (skx: 2.4e-2 at N = 40,
0.35 at N = 50; sp4: 2.5e-3 at N = 50; vortex stays at 1.4e-4). Step counts to convergence therefore differ between
codes, and even between CPU and GPU f64, while the end states agree.

**B2: final state and energy with default stop (1e-6, 10 samples).**

| case | solver | steps | RMS / max \|dm\| vs mumax3 | rel. dE vs mumax3 | max\|m x H\| (Claude-SD evaluator) [A/m] |
|---|---|---|---|---|---|
| sp4 | mumax3 | 510 | n/a | n/a | 62.9 |
| sp4 | gpu64 | 352 | 4.7e-05 / 2.4e-04 | 1.0e-07 | 0.29 |
| sp4 | cpu64 | 419 | 4.5e-05 / 2.3e-04 | 1.0e-07 | 0.44 |
| sp4 | gpu32 | 510 | 2.8e-05 / 1.5e-04 | 1.0e-07 | 1.89 |
| skx | mumax3 | 416 | n/a | n/a | 343 |
| skx | gpu64 | 286 | 5.4e-04 / 5.3e-03 | 1.1e-07 | 1.11 |
| skx | cpu64 | 235 | 5.4e-04 / 5.3e-03 | 1.1e-07 | 3.15 |
| skx | gpu32 | 326 | 5.4e-04 / 5.3e-03 | 1.1e-07 | 7.29 |
| vortex | mumax3 | 109 | n/a | n/a | 177 |
| vortex | gpu64 | 93 | 4.4e-05 / 1.2e-04 | 9.5e-08 | 0.19 |
| vortex | cpu64 | 93 | 4.4e-05 / 1.2e-04 | 9.5e-08 | 0.19 |
| vortex | gpu32 | 95 | 4.2e-05 / 1.2e-04 | 9.4e-08 | 2.45 |

The skyrmion topological charge is Q = -0.8198 (Claude-SD) vs -0.8194 (mumax3). Each code stops at a few A/m in its
own field (Claude-SD gpu32 1.9 to 7.3 A/m; mumax3's own max torque 2.2 to 6.8 A/m); the 63 to 343 A/m that the
Claude-SD evaluator reports on mumax3's states is the demag-kernel difference (about halved with `DemagAccuracy = 12`).
Cross-code energy comparisons must use one evaluator: mumax3's own `E_total` of its final state differs from the
Claude-SD evaluation of the same state by 0.8 % (sp4), 0.8 per mille (skx) and 1.7 % (vortex).

Result: algorithm identity reproduced; the strict "< 1e-3 over 20 steps" step-by-step criterion is not met for sp4
because of the demag kernel difference, not because of the minimiser; the final-state criteria (RMS |dm| < 0.01,
rel. dE < 1e-4) are met.

## B4: user test of a strip-remanence workflow

Question: does a strip-remanence workflow run with default options only after each per-step `relax()` is replaced by
`minimize()`? The workflow saturates a strip along a field tilted 1.5 degrees in the x-y plane, then steps the field
down in 9 steps (1.0 to 0 of B_max) and minimises at each step. Six cases were run (Py_w100_t30, Co_w100_t30,
Co_w200_t50, Fe_w200_t80, CoPt_w100_t10, CoFeB_w100_t1.2; 17 k to 1.69 M cells) with Claude-SD v1.3.0 (f64 and f32
builds) through the Python API (`MinimizeBBGPU` with default `MinimizeBBGPUOptions()`) and through `.mx3` scripts
(every `relax()` replaced by `minimize()`, with and without the default `MinimizerStop`/`MinimizerSamples` written
out), and with mumax3 3.10 `Minimize()` and `relax()` on the same scripts. All final states were evaluated with one
float64 Claude-SD evaluator. Table: `b4_strip_remanence_summary.csv`.

Results:

- **Convergence.** 48 Claude-SD runs x 9 calls = 432 BB calls; every call converged on the default criterion. No step
  cap, stall or NaN, in float32 included. Python API, `minimize()` and explicit-defaults runs are bit-identical within
  a precision, and 5 reruns of Fe_w200_t80 f64 gave identical step counts and mean m.
- **Residual torque.** Final max|m x H| (f64 evaluator): BB f64 0.006 to 1.8 A/m, BB f32 0.02 to 7.5 A/m. mumax3's own
  `maxTorque` is 1.5 to 8 A/m for the in-plane materials. The f64 evaluator gives 240 to 590 A/m on the mumax3
  states; this is the operator (demag kernel) difference of about 3e-4 Ms, not a convergence issue.
- **Energy.** dE/|E| against mumax3 Minimize is <= 3.3e-7 in every case and precision (criterion 1e-4).
- **State.** Raw RMS |dm| against mumax3 Minimize is <= 1.9e-4 for Py, Co_w100, CoPt and CoFeB. For Co_w200_t50
  (0.092 / 0.13) and Fe_w200_t80 (0.53 / 0.76) the raw RMS is large
  because each strip end settled into one of two z-mirror partner states (see below). After aligning each strip
  end, RMS <= 4.7e-4 in all cases.
- **z-mirror degenerate states.** The protocol has no z component in field or seed, so it is symmetric under
  m'(x, y, z) = (mx, my, -mz)(x, y, -z). Each strip end picks a z-chirality by round-off (mean m_z per end about
  +-8.3e-4 for Co, +-5.9e-4 for Fe). Energies agree to <= 3e-7 relative (<= 1e-8 among Claude-SD variants) and mean
  m_y agrees to 1e-5. mumax3 itself is not consistent: on Co_w200_t50 its Minimize and relax pick different partners,
  and on Fe_w200_t80 two relax runs of the identical script differ. Claude-SD f64 and f32 can also pick different
  partners. Cross-code comparisons on thick strips should therefore be made modulo this mirror. This is not a BB
  defect.
- **float32 on large grids.** Fe_w200_t80 needs 12 162 BB steps in f32 against 4 593 in f64 near the stop criterion; it
  converges but is slower than f64 there (157 s vs 91 s).
- **A step-cap finding (not BB).** In float32, the `.mx3` `relax()` default threshold (1 A/m) lies below the f32 noise
  floor (2 to 5 A/m). In the "relax first, then minimize" pattern the first `relax()` reached its step cap of
  500 000 steps in 3 of 6 cases (Co_w100_t30 268 s, Co_w200_t50 992 s, Fe_w200_t80 6 440 s), silently; the following
  `minimize()` converged. In f64 the same `relax()` converged in 400 to 1 600 steps. Recommendation: in f32, start
  with `minimize()` alone, or relax with a threshold >= 5 A/m. (The stall stop added for f32 `RelaxGPU` later
  prints a warning and stops, see B5.)
- **One crash.** One of the f64 mx3 runs on the 1.69 M-cell grid ended with a segmentation fault inside the table/energy
  output path after all nine minimisations had converged and the final state had been saved. It did not reproduce in
  5 reruns. A use-after-free in exactly this path (field energies evaluated on a CUDA stream that the finished
  minimiser had already destroyed) was found afterwards and fixed in v1.3.0 (process-wide pool of solver streams,
  regression test "Solver streams outlive the solver"); the crash has not been seen since, but it was never
  reproduced, so the link is not proven.

User-experience timings (not a formal benchmark): hardware was a cluster node with Tesla P100-PCIE-16GB GPUs, two
independent job streams per node (one per GPU); times are whole-process wall times in seconds including start-up and
FFT setup. mumax3 3.10 was used on the same GPU model.

| case (cells) | Claude-SD BB f64 | Claude-SD BB f32 | mumax3 Minimize | mumax3 relax | BB steps f64 / f32 / mumax3 Minimize |
|---|---|---|---|---|---|
| Py_w100_t30 (100 k) | 2.1 | 1.5 | 2.4 | 34.7 | 1239 / 1905 / 1994 |
| Co_w100_t30 (111 k) | 2.1 | 1.9 | 2.5 | 32.2 | 1334 / 1957 / 1798 |
| Co_w200_t50 (387 k) | 13.4 | 12.2 | 17.7 | 143.6 | 3230 / 5541 / 6016 |
| Fe_w200_t80 (1.69 M) | 91.2 | 157.2 | 216.0 | 2039.7 | 4593 / 12162 / 14216 |
| CoPt_w100_t10 (37.5 k) | 0.7 | 0.7 | 0.8 | 2.6 | 285 / 282 / 267 |
| CoFeB_w100_t1.2 (17 k) | 1.3 | 1.4 | 1.1 | 2.4 | 237 / 242 / 236 |

Earlier Claude-SD f64 `RelaxGPU` runs of this workflow (1 A/m threshold) took 158 s (Py_w100_t30), 147 s
(Co_w100_t30), 1 772 s (Co_w200_t50), 3 s (CoPt) and 122 s (CoFeB); the Fe_w200_t80 run never finished (estimated
about 5 h).

## B5: user paths of the `.mx3` runner and Python API

Seven user paths were run with default options, on one Windows workstation (RTX 5060 Ti, idle at start), against
mumax3 3.11.1, with one evaluator per case (Claude-SD CPU float64 field set built from the script). Pass criteria:
RMS |dm| < 0.01, dE/|E| < 1e-4, convergence without a step cap, no crash or NaN. Per-run table:
`b5_user_paths_table.md`. Timing was not the subject.

Passing: relax-then-minimize on sp4 and skx (all three backends; on gpu32 the relax stage stops on a stall with a
warning and BB then converges); stop/samples sweeps (sp4 and skx, stop in {1e-4, 1e-5}, samples in {5, 20}, plus
defaults; RMS worst 1.3e-3 at the loosest setting, all dE/|E| <= 7.7e-6); `MinimizeWallClockTime` (stops and warns);
the layered-grid Python-API path (GPU f64 vs CPU: RMS 3e-11, same 135 steps; GPU f32 vs CPU: 5.8e-6); and the legacy
`MinimizeMethod = "descent"` path (runs; the CPU stepping fallback ends unconverged, RMS 0.033). Every BB call on
every backend reported converged without hitting the step cap, and no crash or NaN occurred.

Found, with root causes, and recorded as limitations (documented in the user guide where noted):

- `SetGeom` is ignored on the GPU backend of the runner (it warns); the CPU runner passes (vortex RMS 4.4e-5, ellipse
  6.3e-5, skyrmion in disk 7.5e-4). `MinimizeBBGPU.set_mask` exists and works through the Python API.
- The GPU demag field does not apply per-region `Msat` and does so silently; the CPU backend is correct
  (e.g. low-Msat region: CPU RMS 2.6e-5, GPU 2.0e-2, dE 3e-3). The runner should warn or refuse `Msat.SetRegion` on the GPU.
- `Msat = 0` regions are not vacuum in Claude-SD (they stay exchange-coupled to their neighbours), unlike mumax3;
  states differ (RMS 0.12 CPU).
- `SetPBC(a, b, c)` selects an all-axes periodic demag with the k = 0 mode removed; repetition counts and open axes
  are ignored and exchange/DMI stay non-periodic, so periodic cases do not reproduce mumax3's PBC.
- `m = NeelSkyrmion(...)` literal seeds are approximated as uniform +z (with a warning); region seeding
  (`DefRegion` + `m.SetRegion`) works.
- `examples/mx3/regions.mx3` is bistable: both codes' end states are minima of both codes' fields, and the
  trajectories select different ones, so it is a poor regression reference.
- Minor: `E_total` omits the anisotropy term when only a per-region `Ku1` is set.

**Status in the released runner (v1.3.1).** The list above records what this validation found on the tree it
tested. The released `.mx3` runner handles these cases as follows (user guide, "Not implemented (or partial) in the
`.mx3` interpreter"; source `python/micromag/mx3.py`):

- `setgeom` on the GPU backend: `minimize()` uses the BB minimiser with a geometry mask and `relax()` does the same
  (with a warning); `run()` / `steps()` stop with an error and point to the CPU backend.
- Per-region `Msat` on the GPU: the per-region material is attached to the demag, exchange and anisotropy terms;
  a term that cannot take it stops the script with an error instead of falling back to the global value.
- `Msat = 0` regions: `minimize()` treats them as vacuum as mumax3 does; `run()` / `steps()` stop with an error.
- `SetPBC`: an error by default; in `--lenient` mode the approximation described above is used, with a warning.
- `NeelSkyrmion` / `BlochSkyrmion` seeds are built as in mumax3.
- `E_total` includes the anisotropy energy of per-region `Ku1`.

## C9: NB26 skyrmion seed

A Neel skyrmion seed (R = 30 nm, centre at Lx/4) on a 200x100x1 grid with 3 nm cells (Ms 580 kA/m, A 15 pJ/m,
K 0.5 MJ/m^3, D 3 mJ/m^2, alpha 0.05, open boundaries) was relaxed with Claude-SD `MinimizeBBGPU`, `MinimizeGPU`
and `RelaxGPU` and with mumax3 `Minimize()` and `relax()`. The seed is off-centre and not an equilibrium state, and
the outcome depends on the path taken. Topological charge Q after each run:

| code / solver | Q | steps |
|---|---|---|
| seed (Claude-SD evaluation) | -0.9675 | n/a |
| seed (mumax3 evaluation) | -0.9741 | n/a |
| Claude-SD `MinimizeBBGPU` | +2.010 | 105 975 |
| Claude-SD `MinimizeGPU` | -0.869 | 200 000 |
| Claude-SD `RelaxGPU` | -0.865 | 2 000 000 |
| mumax3 `Minimize()` | -2.318 | not recorded |
| mumax3 `relax()` | -0.898 | not recorded |

D = 3 mJ/m^2 lies above D_c computed with the effective anisotropy, so the isolated skyrmion is metastable. The
monotone or damped solvers keep it (Claude-SD `MinimizeGPU` and `RelaxGPU`, mumax3 `relax()`: Q = -0.87 to -0.90),
while the non-monotone Barzilai-Borwein descent leaves its basin in both codes (Claude-SD +2.01, mumax3 -2.32);
which texture BB reaches instead is path-dependent. This is why NB26 pre-relaxes with `MinimizeGPU`. The Q values
here use each code's own estimator (Claude-SD second-order, mumax3 `ext_topologicalcharge` fourth-order), which is
why the seed itself reads -0.9675 and -0.9741; `topological_charge_Q_mumax3()` reproduces the mumax3 estimator.

## Files

- `b4_strip_remanence_summary.csv`: per-run summary of B4 (all runs, all cases).
- `b5_user_paths_table.md`: per-run table of B5.
