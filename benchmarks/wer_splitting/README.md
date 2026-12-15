> **Not the paper's data.** This folder holds the first, development run of the write-error-rate study.
> The manuscript's figures and tables (tag `paper-data-v1.3.1`) use the later records in
> [`../batched_finite_T/wer/`](../batched_finite_T/wer/); the two result sets differ in every file.
> Kept for provenance only.

# F1 — batched rare-event estimation of the STT write-error rate (macrospin)

Code: F1 work tree `D:\Claude-Code-R\Claude-SD-f1` (branch `feat/rare-event-splitting`,
uncommitted on top of `93aa7d4`):
`BatchedMacrospinGPU::{set_weights, resample, get_rng_ids}` (engine primitive),
`python/micromag/rare_event.py` (drivers), `tests/test_rare_event_gpu.cpp`,
`tests/python/test_rare_event.py`, USER_GUIDE §8.10 "Rare-event write-error rate".

## Problem and reference

Physics identical to `benchmarks/stt_fp/` (manuscript Fig. batchstt): Ms = 580 kA/m,
K = 0.5 MJ/m³, α = 0.02, P = 0.5, Λ = 1, d = 10 nm, V = (10 nm)³, T = 300 K
(Δ = 120.7), p ∥ easy ∥ z, start at m = +z, J = i·J_c0 (analytic J_c0).
**WER(t) = P(m_z(t) > −0.5)**, i.e. the bit is still unswitched when a pulse of
length t ends. Integrator: batched Depondt–Mertens, dt = 1e-13 s (dt = 5e-14 s
for the time-step checks).

Reference: `fp_wer.py` — the Brown Fokker–Planck model and Scharfetter–Gummel
discretisation of `../stt_fp/fp_axial.py` (imported), with two changes needed
for the tail: the unswitched mass is summed directly (no 1 − P_sw cancellation),
and time stepping is BDF2 after Rannacher backward-Euler start-up. Time error
≤ 1e-3 relative; the spatial error is first order (ratio of successive
differences 1.97–1.99 for N = 8k→64k), so the reference is the Richardson value
2W(32k) − W(16k), and the FP error bar is |Richardson − W(32k)| (≤ 1 % ; the
Richardson values from 16k/32k and 32k/64k agree to 5e-5 relative). Table:
`results/fpref.csv`.

## Algorithms

* **Engine primitive** `resample(src, w)`: one device gather; slot r takes the full
  replica state of slot src[r] (m, J, T, F2 material coefficients, flags, step
  counter) and weight w[r]; src = −1 empties a slot. Slot r draws from Philox
  subsequence `r + offset + rngid[r]·R`; a slot that continues its own trajectory
  keeps its stream, every other slot gets rngid += 1, so no (subsequence,
  counter) pair is ever drawn twice. Per-step kernel unchanged.
* **Weighted ensemble (WE)** (Huber & Kim 1996): every τ = 25 ps the 256 slots of a
  group are binned in s = 1 − m_z (30 log bins 1e-7…1 plus 4 bins on the
  switched side), each occupied bin gets an equal share of the slots, systematic
  resampling inside the bin, child weight W_bin/n_bin. Unbiased for any binning;
  group weight conserved exactly; every slot stays active.
* **Roy-type fixed-threshold splitting** (Roy et al., IEEE TMAG 52, 3402106 (2016)):
  every τ, trajectories with m_z > m_split (0.95/0.95/0.97 for i = 1.5/2/3, Roy's
  optimum trend) are split in two (half weight) into free slots; trajectories with
  m_z ≤ m_kill are discontinued and counted switched. In fixed slots a split needs
  a free slot (random subset if there are more candidates). We use m_kill = x_thr
  = −0.5; Roy's m_kill = 0 together with x_thr = −0.5 is biased (below).
* FFS / AMS were not implemented: both target first-passage events (rates,
  reaching B before A), whereas the WER is a fixed-horizon state probability under
  a time-dependent ensemble; WE answers it directly and gives the whole WER(t)
  curve from one run.

Every run holds G = 256 independent groups × 256 slots (R = 65 536) in **one
engine**; groups never exchange replicas, so the group estimates are i.i.d. and
the CI is the Student-t interval of the group means (G − 1 dof).

## Results (all from `results/*.csv`; `make_figures.py` regenerates tables and figures)

### 1. Unbiasedness vs direct MC (1e-1 … 1e-3) — `results/summary_mc.csv`

Direct MC: 2²⁰ trials per current. 13 (i, t) points, i ∈ {1.5, 2, 3}.

| estimator | max abs z vs MC | estimate/MC |
|---|---|---|
| weighted ensemble | 2.14 | 0.955–1.033 |
| Roy-type splitting, m_kill = −0.5 | 2.08 | 0.938–1.055 |
| Roy-type splitting, m_kill = 0 (Roy's level, x_thr = −0.5) | 17.8 | 0.780–0.940 (biased low) |

Direct MC vs FP: max abs z = 0.96 (validates the FP reference and the dynamics).
The m_kill = 0 bias is a threshold mismatch: trajectories discontinued at
m_z ≤ 0 that are still above −0.5 at the output time are counted switched.

### 2. Agreement with Fokker–Planck down to 1e-10 — `results/summary_fp.csv`, `results/summary_calib.csv`, `fig_wer_fp.png`, `fig_calib.png`

Single runs (G = 256, t up to 4.25 / 2.25 / 1.25 ns for i = 1.5 / 2 / 3; lowest FP
WER 3.0e-10 / 3.9e-10 / 7.3e-11): WE estimate/FP 0.89–1.12, max abs z = 2.7;
Roy-type 0.59–1.46 with per-run relative sem up to 59 % in the tail.

CI calibration: 8 independent runs per case (different seeds). The run-to-run
spread over the mean reported sem ("dispersion") is 0.45–1.34 for WE (CI not
too narrow); χ² of the 8 runs vs FP (8 dof) 0.3–15.3.
Pooled (8 × 256 groups) estimate / FP:

| case | WER range (FP) | pooled/FP | max abs z (pooled) |
|---|---|---|---|
| WE i = 2, dt = 1e-13 | 0.52 … 3.9e-10 | 0.984–1.004 | 0.90 |
| WE i = 3, dt = 1e-13 | 0.92 … 7.3e-11 | 0.985–1.004 | 0.64 |
| WE i = 1.5, dt = 1e-13 | 0.16 … 3.0e-10 | 1.005–1.049 | 3.4 (2.4 with reported sems) |
| WE i = 1.5, dt = 5e-14 | 0.16 … 3.0e-10 | 0.993–1.021 | 1.4 |
| Roy-type i = 2, dt = 1e-13 | 0.52 … 3.9e-10 | 0.969–1.150 | 1.9 |

The 3–5 % excess at i = 1.5 below 1e-7 with dt = 1e-13 disappears at dt = 5e-14:
it is the time-step error of the dynamics accumulated over the longest pulses
(4 ns), not an estimator bias. At i = 2 the dt = 1e-13 vs 5e-14 runs agree within
1.3σ (`results/summary_dt.csv`).

### 3. Efficiency (cost in replica-steps) — `fig_efficiency.png`

WNRV = (replica-steps per group up to t) × (relative variance per group);
direct MC: (t/dt)(1 − p)/p. Gain = WNRV_MC / WNRV (single runs, `summary_fp.csv`):

| WER (FP) | WE gain i = 1.5 / 2 / 3 | Roy-type gain i = 1.5 / 2 / 3 |
|---|---|---|
| ~1e-1–2e-1 | 0.57 / 0.28 (at 0.52) / 0.68 | 0.87 / 1.15 / 1.17 |
| ~2e-3 | 12 / 13 / 4.7 (at 5.9e-3) | 6.3 / 4.2 / 1.9 |
| ~1e-6 (3e-6–4e-6) | 2.7e3 / 2.9e3 / — | 360 / 275 / — |
| ~1e-9 (1.4e-9–1.8e-9) | 4.2e6 / 2.5e6 / 2.0e6 | 4.6e4 / 2.1e5 / 6.0e5 |

Example: i = 2, WER(2.125 ns) = 1.8e-9 — one WE run of 65 536 slots
(5.4e6 replica-steps per group, 1.4e9 in total) gives a 5.8 % relative standard
error; 10 % needs 4.7e8 replica-steps, direct MC 1.2e15. For WER ≳ 0.1 WE is
less efficient than direct MC (gain 0.3–0.7), as expected (slots are spent in
rare bins).

### 4. Occupancy after branching

| estimator | active slots / R (min over the run) |
|---|---|
| weighted ensemble | 1.000 (by construction, all cases) |
| Roy-type, i = 1.5 / 2 / 3 | 1.000 / 0.910 / **0.189** |

Falsification check (plan: occupancy < 30 % or FP disagreement below 1e-6):
WE passes both (occupancy 100 %; pooled FP agreement within 2 % at i = 2, 3 and,
with dt = 5e-14, at i = 1.5). The Roy-type rule in fixed slots **fails** the
occupancy criterion at i = 3 (19 %): at large current few trajectories stay
above m_split, so the slots freed by discontinued trajectories stay empty.

Indicative wall clock (local RTX 5060 Ti shared with other jobs, NOT a
performance claim, no bench lock): i = 2, R = 65 536, 22 500 steps: plain
`run()` 5.1 s, WE 9.1–9.8 s. The extra time is the host side of each resample
(D2H of m/weights/flags, numpy decision, H2D of src/weights) every 250 steps; the
device gather itself is one launch. A timing claim would need the bench-locked
ubuntu94/98 runs.

## Novelty statement (for the manuscript, to be reviewed)

Importance splitting for STT-MRAM WER is prior art: Roy, Pramanik, Register &
Banerjee, IEEE TMAG 52, 3402106 (2016) used fixed-threshold time-interval
splitting with mumax3 and reached WER ~1e-9 with ~1e3 ongoing trajectories
(100 sets). What is added here: the branching (clone with fresh counter-based
noise stream, merge, kill, weights) is an operation of the replica-batched GPU
engine, so many independent splitting ensembles run inside one GPU launch per
step with all slots busy, the CI comes from the i.i.d. groups of the same run,
and the estimator is the weighted ensemble (unbiased, fixed population, whole
WER(t) curve per run); Roy-type splitting is provided for comparison in the same
engine. Do not write "first".

## Limitations

* Macrospin only. `BatchedLLGGPU` has no per-replica RNG stream ids
  (noise subsequence r·N + idx + offset), so cloning would reuse streams; the
  micromagnetic demo (plan F1 step 2) needs that kernel change first.
* Binning in s = 1 − m_z is the natural coordinate for the axially symmetric
  macrospin; for multi-cell switching the progress coordinate is a choice the
  result can be sensitive to.
* Time-step bias of the dynamics dominates the tail error at long pulses
  (dt = 1e-13: +3–5 % at 1e-9 for i = 1.5); use dt ≤ 5e-14 there.
* CI from G = 256 group means: in the tail the group estimates are skewed
  (Roy-type most), so a single run's t-interval can be optimistic; the
  8-run calibration above is the check.
* Indicative timings only (see §4).

## Files

| file | content |
|---|---|
| `fp_wer.py` | FP WER reference (reuses `../stt_fp/fp_axial.py`) |
| `common.py` | parameters, engine factory, FP Richardson helper |
| `run_wer_splitting.py` | stages `fpref mc fp dt calib calibdt kill0` → `results/<stage>.csv` (+ `_groups.npz` per-group estimates, `_meta.json`) |
| `make_figures.py` | `results/summary_*.csv`, `fig_wer_fp.png`, `fig_efficiency.png`, `fig_calib.png` |

Reproduce (Windows, F1 CUDA build): `python run_wer_splitting.py fpref mc fp dt calib calibdt kill0`
then `python make_figures.py` (~45 min on an RTX 5060 Ti; set `MICROMAG_BUILD`
to use another build).
