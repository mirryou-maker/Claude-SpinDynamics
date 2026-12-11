*(English translation; the original Korean text is in README.ko.md.)*

# Fair comparison of replica batching (best-vs-best) — 2026-12-01

> **Current data (Claude-SD v1.3.0, 2026-12-09 and 2026-12-11): `results_v130/`.** `run_timing_v130.sh` ran the
> measurements, `compare_v130.py` compares them with the earlier campaigns described below, and
> `make_table_s10.py` writes the rows of SI Table S10. The text below documents the 2026-12-01 campaigns.

Purpose: the manuscript (`paper/tex/main.tex`, abstract line 63, main text lines 440–470) states that replica batching is
43–155× (RTX 5060 Ti) / 30–74× (RTX 3070 Ti) faster than "single-replica (R=1) run time × R",
i.e. relative to **sequential execution**. We compared it, on the same GPU, with the stronger alternatives
that a reviewer could raise:

(A) K single-replica processes run **concurrently** (without MPS / with CUDA MPS),
(B) **tiling** R magnets into one mumax3 grid with a gap g (g = 1×, 3× the magnet size),
(C) K concurrent mumax3 single-magnet processes,
(D) mumax+ multi-magnet → **not installed, so not measurable** (not installed on ubuntu94 or ubuntu98; ubuntu98 has only a script).

We could not measure multiple CUDA streams/threads inside one process. `BatchedLLGGPU.run()` uses the default stream
and does not release the GIL, so concurrent execution inside one process cannot be created without modifying the library.

## Falsification condition and verdict

> Falsification condition: if, in the manuscript's grid range (macrospin, 8×8, 16×16), batching is less than 2× faster than the best
> concurrent alternative, restate batching as a convenience/accuracy feature (no crosstalk, per-replica parameters, single process)
> rather than a speed feature.

**Verdict: for multi-cell grids (8×8, 16×16) the condition holds. The speed claim in the manuscript must be rewritten.**

- Compared with **concurrent independent processes** (Claude-SD R=1, K copies, with MPS, best K), batching is more than 2× faster over the whole manuscript range.
  - RTX 2060: macrospin 59×, 8×8 35×, 16×16 8.8×
  - RTX 3070 Ti: 27×, 20×, 5.6×
  - These are 3–5 times smaller than the sequential-baseline ratios (280×/61×/24× on the 2060), because MPS concurrency closes that much of the gap to the sequential baseline.
- Compared with **mumax3 tiling** (gap = 1×), multi-cell grids are less than 2×.
  - RTX 2060: 8×8 1.79×, 16×16 1.62×
  - RTX 3070 Ti: 1.52×, 1.46×
  - Only the macrospin (one-cell tiling) is above 2×, at 7.1× / 7.3×.
  - For this problem (80 nm PMA free layer), crosstalk at gap = 1× is not detectable in P_sw (§4 below). Tiling must therefore be accepted as a legitimate alternative.
- Outside the manuscript range:
  - 32×32: 2.2× (2060) / 1.7× (3070 Ti) against independent processes, 1.3–1.5× against tiling.
  - 64×64: about 1.05×. The advantage disappears.
  - 128×128 (2060): **0.57×**. A single float32 mumax3 run is faster than batching.

## 1. Method

- **Physical problem**: NB31 MTJ free layer.
  - Cells 5×5×1.5 nm. An n×n-cell magnet is (5n nm)².
  - Ms = 1.0 MA/m, A = 15 pJ/m, Ku = 1.0 MJ/m³ (+z), α = 0.02.
  - Slonczewski STT: P = 0.5, Λ = 1, p = +z, d = 1.5 nm.
  - T = 300 K, dt = 1e-13 s, demag ON (open BC), H = 0.
  - Defined in `fair_common.py`.
  - The macrospin is the single-cell approximation of the same layer (`BatchedMacrospinGPU`).
- **Integrator**: both sides use second order and fixed dt. Two effective-field evaluations per step, one noise draw.
  - Claude-SD: Depondt–Mertens.
  - mumax3: Heun (`SetSolver(2)`, `FixDt`).
- **Precision**:
  - mumax3 supports float32 only.
  - Claude-SD was measured with both the f64 and the f32 build.
  - **The batched demag (`BatchedDemagGPU`) uses double cuFFT and kernels even in the f32 build.** The f32 build therefore does not speed up batching (table T4). Since the FP64 ratio of GeForce is 1/32 (2060) and 1/64 (3070 Ti), this favors mumax3.
- **Throughput unit**: replica·steps/s (advancing one magnet by one step = 1).
- **Timing**:
  - Warm-up (200–300 steps, cuFFT plans and kernel cache) is excluded.
  - Claude-SD: the interval of `run(n)` followed by a D2H synchronization. 5 repeats, median and IQR (± in the tables is IQR/2).
  - mumax3: timestamps taken with `Now().UnixNano()` per chunk inside the script. Process start and kernel load are excluded (favors mumax3).
  - **Concurrent runs**: the aggregate throughput is computed in the common window in which all K processes are in the measurement interval.
    - Based on chunk timestamps (`bench_csd.window_throughput`).
    - Claude-SD aligns the start with a barrier.
    - 3 repeats.
  - **Sequential baseline** is R × t(R=1) exactly as defined in the manuscript. The value from 16 actual sequential runs creating new objects (6.85e3 rep·step/s, 16×16, 2060) agrees with the extrapolated value (7.16e3) to about 4 %.
- **MPS**: worked without sudo with user privileges (`nvidia-cuda-mps-control -d`, separate pipe directory). It applies only to clients that have the corresponding environment variables, and was always shut down after the measurement.
- **R range**: 16–1024 (1, 16, 64, 256, 1024 on the 2060). K range:
  - 2060: up to 32
  - 3070 Ti: up to 32. We did not try more because of the 15 GB RAM.
- **mumax3 tiling**: grids were tried only up to 4096² (8192² was skipped).
- **mumax+**: not installed. A **mumax3 single 1×1×1 grid** makes mumax3 panic, so there is no mumax3 single value for the macrospin.

## 2. Machines, environment and idle state

On ubuntu98, another agent (AMR P0) was initially using the GPU at 100 %. Following the coordinator's instruction, **the full measurement was
done on ubuntu94**, and after ubuntu98 became idle, **the key grids (macro–64×64) were repeated on ubuntu98**.

| Host | GPU | Driver / CUDA runtime | Claude-SD | mumax3 |
|---|---|---|---|---|
| ubuntu94 | RTX 2060 6 GB (sm_75) | 595.99.02 / nvcc 13.3 | HEAD 7e56a24 (v1.1.0, includes the STT fix), freshly built from `git archive`, sm_75, f64+f32 | 3.11.1 (CUDA 12.9, copied from ubuntu98) |
| ubuntu98 | RTX 3070 Ti 8 GB (sm_86) | 580.178.04 / nvcc 12.6 | same HEAD, sm_86, f64+f32 | 3.11.1 |

The existing ubuntu98 source tree differs from HEAD in 20 files, so it was not used. HEAD was freshly unpacked and built in `~/work/bfair/csd`
(`build_ubuntu9x*.sh`). It was not pushed to GitHub.

The idle reports at the time the bench_guard lock was taken are in `results/<host>/lock_idle_report*.json`. In every session CPU was 0.4–0.6 %, GPU 0 %, busy processes 0.

- ubuntu94: full measurement 04:30–07:00, macrospin tiling added at 07:07 and 07:08.
- ubuntu98: key grids at 07:11, MPS saturation check at 07:51.

During the measurements the clock was 1845–1860 MHz (70–78 °C) for the 2060 and 1920 MHz for the 3070 Ti. They are recorded in `gpu_before/after` of each JSON.
The lock was `release`d every time (`bench_guard status`: no active locks).

## 3. Results

### 3.1 Key table — f64 batching versus the best alternative

**RTX 2060 (ubuntu94)** — `results/ubuntu94/tables.md` T0

| Grid | Batching f64 (best R) | Best independent-process alternative | Ratio | Best alternative (including tiling) | Ratio |
|---|---|---|---|---|---|
| macrospin | 2.76e7 (R=1024) | CSD K=8 + MPS 4.69e5 | **58.8×** | mumax3 one-cell tile gap 1× 3.90e6 | **7.1×** |
| 8×8 (40 nm) | 7.69e5 (1024) | CSD K=2 + MPS 2.22e4 | **34.7×** | mumax3 tile gap 1× 4.29e5 | **1.79×** |
| 16×16 (80 nm) | 1.74e5 (1024) | CSD K=8 + MPS 1.97e4 | **8.8×** | mumax3 tile gap 1× 1.07e5 | **1.62×** |
| 32×32 (160 nm) | 4.02e4 (1024) | CSD f32 K=16 + MPS 1.84e4 | 2.19× | mumax3 tile gap 1× 2.69e4 | 1.49× |
| 64×64 (320 nm) | 8.04e3 (256) | CSD K=32 + MPS 7.62e3 | 1.06× | same | 1.06× |
| 128×128 (640 nm) | 1.92e3 (1024) | mumax3 single 3.37e3 | **0.57×** | same | **0.57×** |

**RTX 3070 Ti (ubuntu98, the 30–74× platform of the manuscript)** — `results/ubuntu98/tables.md` T0

| Grid | Batching f64 | Best independent-process alternative | Ratio | Best alternative (including tiling) | Ratio |
|---|---|---|---|---|---|
| macrospin | 2.73e7 | CSD K=32 + MPS 1.01e6 (still increasing with K) | **27×** (upper bound) | mumax3 one-cell tile 3.75e6 | **7.3×** |
| 8×8 | 1.23e6 | CSD K=16 + MPS 6.29e4 | **19.6×** | mumax3 tile gap 1× 8.11e5 | **1.52×** |
| 16×16 | 2.96e5 | CSD K=16 + MPS 5.31e4 | **5.6×** | mumax3 tile gap 1× 2.02e5 | **1.46×** |
| 32×32 | 6.58e4 | CSD K=24 + MPS 3.93e4 | 1.68× | mumax3 tile gap 1× 5.07e4 | 1.30× |
| 64×64 | 1.33e4 | CSD K=32 + MPS 1.28e4 | 1.04× | same | 1.04× |

The ratios relative to the sequential baseline (the manuscript definition) are as follows. The manuscript numbers cannot be compared directly because they use a different (unstable, §6) geometry.

- RTX 2060: 280× / 61× / 24× / 6.7× / 1.9× / 1.2×
- RTX 3070 Ti: 293× / 104× / 42× / 11× / 2.8×

### 3.2 Observations on concurrent execution

- **Running K processes without MPS gives no gain.**
  - Claude-SD reaches 0.85–0.90 times a single process, and mumax3 about 0.5 times (time sharing).
  - "Just run several at once" therefore only makes sense with MPS.
- **With MPS, the aggregate throughput of Claude-SD R=1 increases.**
  - RTX 2060: 1.8–4.9 times (macro K=8 4.9×, 16×16 K=8 2.8×, 8×8 K=2 1.8×)
  - RTX 3070 Ti: 2.7–11 times (16×16 K=16 7.6×, macro K=32 10.8×, 64×64 2.7×)
  - Multi-cell grids saturate at K≈16–24 and decrease above that (`T3`).
- mumax3 + MPS peaks at K=2 on the 2060 (1.7–1.8×) and at K=8–16 on the 3070 Ti (about 3×).

### 3.3 mumax3 tiling throughput

- It improves with larger R and saturates at a grid of about 512²–1024².
- Gap = 3× is 4 times slower than gap = 1× because the grid has 4 times as many cells (magnet occupancy 1/16 versus 1/4).
- Details are in `tables.md` T5.

## 4. Crosstalk and accuracy (P_sw, functional run, ubuntu98)

Conditions: 16×16 (80 nm) free layer, P_sw = P[⟨m_z⟩(2 ns) < −0.5], J = 2.5/2.6/2.7 ×10¹¹ A/m². Result files are `results/psw_*.json`.

| Method | J=2.5 | J=2.6 | J=2.7 |
|---|---|---|---|
| Claude-SD batching (R=768 once) | 0.152±0.022 | 0.445±0.031 | 0.789±0.025 |
| Claude-SD R=1 single, 768 runs (8 processes) | 0.172±0.024 | 0.457±0.031 | 0.770±0.026 |
| mumax3 isolated single (96 runs per J) | 0.177±0.039 | 0.458±0.051 | 0.740±0.045 |
| mumax3 tile gap 7× (R=64) | 0.141±0.043 | 0.516±0.062 | 0.781±0.052 |
| mumax3 tile gap 3× (R=256) | 0.137±0.021 | 0.434±0.031 | 0.758±0.027 |
| mumax3 tile gap 1× (R=256) | 0.148±0.022 | 0.406±0.031 | 0.766±0.026 |

- **Accuracy**: batching and concurrent single runs agree within the binomial error (z = −0.60, −0.27, +0.53).
  - They also agree with the isolated runs of mumax3, an independent code (|z| ≤ 0.96).
  - No parameter was tuned. mumax3 differs only in the sign convention of J (JSIGN = −1).
- **Crosstalk**: tile gaps 1× and 3× give |z| ≤ 1.6 against the isolated reference at every J. Nothing was detected at N = 256.
  - The J=2.6 value at gap 1× deviates most (−0.05, z = −1.57). Its direction, however, is opposite to the expectation that the neighbor stray field helps switching (P_sw increase).
  - The stray field computed by the dipole sum (`stray_field.py`, all neighbors +z) is as follows.
    - 16×16, gap 1×: H_z = −1.75 kA/m (−2.2 mT, 0.30 % of H_K,eff)
    - gap 3×: −0.20 kA/m (0.03 %)
  - For this PMA free layer the crosstalk of gap 1× tiling is negligible. Tiling therefore cannot be excluded as an "inaccurate alternative".
- **Limits of generalization**: crosstalk may be larger for in-plane magnets, thinner gaps, higher precision (N ≫ 256) and systems with stronger magnetostatic coupling (SAF, large Ms·thickness). This was not checked here.

## 5. Real advantages of batching (other than speed)

- **Crosstalk is structurally zero.** No gap choice or verification is needed, and there is no wasted computation on empty cells (with gap 3× tiling, 94 % of the computation is vacuum).
- **Per-replica J, T and noise stream**: handled with one per-replica vector.
  - mumax3 tiling can also give per-replica J and T through regions (at most 255). It is impossible for R > 255, however, and a region must be created for each replica.
- **Single process, single context**: no MPS daemon is needed, and there is no 170 MB of VRAM per process or host-RAM overhead.
- Variable-length trials are handled by retire/refill; tiling or multiple processes can hardly achieve the same effect.
- R=1 and batching are reproducible through the Philox (seed, replica, step) stream.

## 6. Side findings (about the manuscript and the library, not fixed)

1. **The parameters of the existing microbenchmark of manuscript Supplementary Table S10 (`benchmarks/batching/bench_batching.py`) are numerically unstable.**
   - Conditions: cells 2×2×1 nm, A = 15 pJ/m, dt = 1e-13 s.
   - 16×16+demag goes to |⟨m⟩| → 0 within 400 steps even at T = 0, and is stable at dt = 2e-14 s.
   - 8×8 (no demag) also has |⟨m⟩| ≈ 0.007 (random) at 300 K.
   - Because the steps are fixed, the amount of computation is the same, so the time values themselves are probably mostly representative. They come from integrating an unphysical state, however, so we recommend replacing this benchmark with this one (NB31 geometry).
2. **`BatchedDemagGPU` performs the FFT in FP64 regardless of the precision option.**
   - On GeForce GPUs this is probably the bottleneck of batched multi-cell grids (f32-build throughput = f64-build throughput).
   - Implementing an f32 batched demag may change the ratio against tiling. It was not measured because modifying the library was out of scope (an estimate, unverified).
3. The existing `~/repos/Claude-SpinDynamics` tree on ubuntu98 differs from HEAD (not a git repository).

## 7. Proposed replacement text for the manuscript (English; the manuscript is not modified)

**Abstract (around line 63)**, existing: "Replica batching advances finite-temperature ensembles in one kernel launch per step, at 43--155 times the throughput of single-replica runs."

> Replica batching advances finite-temperature ensembles in one kernel launch per step, with exactly decoupled
> replicas that carry their own currents, temperatures and noise streams; for free layers of up to 256 cells it is
> 6--59 times faster than single-replica runs sharing the GPU through CUDA MPS, but only 1.5--1.8 times faster than
> tiling the replicas into one mumax3 grid.

**Replacement for the main text (microbenchmark paragraph, around lines 452–466):**

> We benchmarked batching against the strongest alternatives available on the same GPU (Supplementary Table S10,
> \path{benchmarks/batching_fair/}): $K$ concurrent single-replica processes, with and without CUDA MPS, and $R$ copies of
> the free layer tiled with a one-size gap in a single \mx{} grid. The problem was the MTJ free layer of
> Fig.~\ref{fig:batchstt} ($5\times5\times1.5$\,nm cells, demagnetization, STT, 300\,K), with second-order fixed-step
> integrators in both codes and start-up excluded. On an RTX 2060 (RTX 3070 Ti), batching delivers 59 (27), 35 (20) and
> 8.8 (5.6) times the throughput of the best concurrent single-replica configuration for a macrospin and for
> $8\times8$ and $16\times16$ cells; without MPS, concurrent processes give no gain over sequential runs. Against tiling
> in \mx{}, the margin is 7 times for the macrospin but only 1.5--1.8 times for $8\times8$ and $16\times16$ cells.
> The advantage vanishes at about $64\times64$ cells, and at $128\times128$ cells a single float32 \mx{} run is faster,
> probably because the batched demagnetization is computed in double precision on GPUs with low FP64 throughput. For this layer, tiling with a one-size gap changes
> $P_\mathrm{sw}$ by less than the binomial error ($N=256$; neighbour stray field 0.3\% of $H_{K,\mathrm{eff}}$), so the
> main benefits of batching for multi-cell grids are structural: replicas are exactly decoupled without vacuum padding,
> carry individual currents, temperatures and noise streams, and run in one process with variable-length trials
> (retire/refill). Batched and concurrent single-replica runs give the same $P_\mathrm{sw}$ within binomial error.

We recommend replacing the sentences "43--155$\times$ … rising to 66--616$\times$ at R=1024" and "30--74$\times$" with the paragraph above. To keep the sequential-baseline
ratios, state the baseline as "relative to running the trials one after another". In that case it must also be stated that
the MPS-concurrent baseline gives ratios 3–5 times smaller.

## 8. Files

| File | Content |
|---|---|
| `fair_common.py` | Physical parameters, Claude-SD object creation, mumax3 script (single and tiled) generation, OVF reading |
| `bench_csd.py` | Claude-SD batching R scan + sequential check / K concurrent processes (barrier, common-window throughput) |
| `bench_mx3.py` | mumax3 single / K concurrent / tiling throughput (timestamps inside the script) |
| `psw_crosstalk.py` | P_sw accuracy and crosstalk functional run |
| `stray_field.py` | Dipole sum of the neighbor stray field |
| `run_timing.sh`, `run_timing_key.sh` | Measurement sequence run under the lock (including MPS on/off) |
| `build_ubuntu94.sh`, `build_ubuntu98_f64.sh`, `build_ubuntu98_f32.sh` | Per-host builds |
| `make_report.py` | JSON → `results/<host>/tables.md`, `summary.json`, `batching_fair_<host>.png` (`HOST_TAG=ubuntu94|ubuntu98`) |
| `results/psw_*.json`, `results/stray_field.json`, `results/functional.log` | Functional run results (ubuntu98, no lock needed) |
| `results/ubuntu94/*`, `results/ubuntu98/*` | Raw timing JSON, logs, environment (`env_timing*.txt`), lock idle reports |
| `batching_fair_ubuntu94.png`, `batching_fair_ubuntu98.png` | (a) best throughput per method, (b) batching ratio, (c) P_sw comparison |

Regenerate: `HOST_TAG=ubuntu94 python make_report.py`, `HOST_TAG=ubuntu98 python make_report.py`.
