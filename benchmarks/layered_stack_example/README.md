# Layered-z user example: pMTJ pillar with 1.2 / 1.0 / 3.0 nm layers

**Question a user asks** (mumax3 issue #378): can each layer of a multilayer have its own
z cell size? On a uniform grid the z cell must divide every layer thickness, so a 1.2 nm free
layer on a 1.0 nm spacer and a 3.0 nm reference layer forces dz = 0.2 nm on the whole stack
(26 layers). This folder compares, with the released CPU module (v1.3.1, float64,
`build/windows-msvc/python`, `py -3.13`), what a user gets from

| grid | construction | z cells (free / spacer / ref) | layers |
|---|---|---|---|
| **L** | `mm.StructuredGrid.layered(n, n, dx, dx, [1.2, 1.0, 3.0] nm)` | 1 / 1 / 1 | 3 |
| **F** | uniform dz = 0.2 nm (reference) | 6 / 5 / 15 | 26 |
| **C** | uniform dz = 1.0 nm, thicknesses rounded to 1 / 1 / 3 nm | 1 / 1 / 3 | 5 |

Nothing in `src/`, `include/`, `python/` or `tests/` was changed.

## Model (`lstack.py`)

* Circular pillar, diameter 48 nm, in-plane cell 2 nm (24 x 24; cells outside the disk have
  Ms = 0). In-plane mesh is identical for all three grids, so only the z treatment differs.
* Free layer (bottom): CoFeB-like, Ms = 1.1e6 A/m, A = 1.5e-11 J/m, bulk Ku = 9e5 J/m^3 along z
  (perpendicular). **PMA is chosen** because (i) the dipolar offset field from the reference
  layer is the standard figure of merit of perpendicular MTJs, and it is set by the
  reference-free separation, i.e. exactly by the layer thicknesses being tested; (ii) a
  circular in-plane free layer has no easy axis, so an in-plane loop would need an ellipse
  and would mainly test shape anisotropy rather than the stack. Ku is chosen so that the
  effective anisotropy field is a few hundred mT (thin-film estimate 2Ku/mu0Ms - Ms ~ 0.25 T).
* Spacer: Ms = 0, A = 0, K = 0 through `MaterialField3D` (no exchange across it).
* Reference (top): Ms = 1.0e6 A/m, A = 1.5e-11 J/m, Ku = 5e6 J/m^3 (mu0 H_K ~ 10 T), so it stays
  fixed (checked: reference <mz> >= 0.99998 in every accepted loop state).
* Energy terms: demag (`DemagField` with per-cell Ms; on L this is the layered engine, on F/C
  the uniform FFT engine), exchange and uniaxial anisotropy with per-cell material, Zeeman.

## Observables and why they can distinguish the grids

For a **uniform** m the layered kernel equals the sub-layer average of the fine-grid kernel by
construction (tests/python/test_layered.py), so a static uniform comparison is no evidence.
The observables here involve non-uniform states and a switching instability:

1. **Free-layer easy-axis loop** (`run_loop.py`): field along z tilted 1 deg toward +x. Each
   branch starts from the relaxed remanent P (descending) or AP (ascending) state and steps the
   field by 10 mT, relaxing each point from the previous state with the BB minimizer
   (`mm.minimize_bb`). After the first point that leaves the branch, bisection between the
   last accepted state and that field narrows the bracket to <= 0.05 mT (final bracket
   0.039 mT); H_sw = bracket midpoint. Offset = (H_sw+ + H_sw-)/2 (dipolar coupling), half
   width = (H_sw+ - H_sw-)/2. The switching field is the instability field of a non-uniform
   (edge-tilted) metastable state, so it depends on the full spatial structure, the free-layer
   thickness and the z-resolved stray field.
2. **Stray field of the reference layer on the free layer** for the relaxed P and AP states:
   demag with the free-layer Ms set to 0, averaged (thickness-weighted) over free-layer disk
   cells; plus the in-plane map (z-averaged over the free layer's sub-layers on F), compared
   cell by cell to F.
3. **FMR at remanence** (`run_fmr.py`): relaxed P state, free layer rotated by 3 deg about y,
   RK45 ringdown (CPU DOPRI5, default tolerances rtol 1e-4, atol 1e-6), alpha = 0.01, 1 ns;
   free-layer <mx>(t) fitted to a damped cosine.

All three grids use the same scripts and settings. Branch-leaving test (`left_branch`): free
<mz> crosses +-0.5 or the reference <mz> drops below 0.99 (see "Pitfalls").

Production settings (same for L, C, F): BB `stop_max_dm = 1e-8` (10 samples), 10 mT coarse
step, 0.05 mT bisection tolerance, 1 deg field tilt, OMP_NUM_THREADS = 8. Why 1e-8 rather than
the default 1e-6: see "Noise floor" (F is not converged at the default).

## Results (2026-12-16, v1.3.1 CPU float64, Windows, Core Ultra 7 265KF)

Source: `results/summary.json` / `summary.csv` (made by `summarize.py` from
`results/bench/result_*_rep*.json`, `fmr_*.json`). Fields in mT (mu0 H). Stray field = reference-layer
field on the free layer, z component, free-layer average, relaxed P state.

| grid | layers | cells | H_sw+ | H_sw- | offset | stray (P) | f_FMR (GHz) | loop wall (s), 2 reps | FMR wall (s) | FMR RK45 steps |
|---|---|---|---|---|---|---|---|---|---|---|
| **F** (reference) | 26 | 14976 | 246.97 | -447.79 | -100.41 | 109.226 | 14.0714 | 609, 549 | 2029 | 285493 |
| **L** layered | 3 | 1728 | 246.89 | -447.75 | -100.43 | 109.246 | 14.0715 | 55, 40 | 38 | 6485 |
| **C** coarse | 5 | 2880 | 227.44 | -432.01 | -102.29 | 110.822 | 13.6115 | 52, 46 | 72 | 14922 |

Errors relative to F:

| grid | dH_sw+ | dH_sw- | d offset | d stray (P) | stray map rms / max (per cell) | d f_FMR |
|---|---|---|---|---|---|---|
| **L** | -0.08 | +0.04 | -0.02 | +0.02 | 0.06 / 0.14 | +0.13 MHz |
| **C** | -19.5 | +15.8 | -1.9 | +1.6 | 2.2 / 4.6 | -460 MHz (-3.3 %) |

The relaxed free layer is uniform through its thickness on F (max deviation of a sub-layer mz from
the sub-layer mean 8.5e-5), which is why one 1.2 nm cell (L) reproduces it.

Cost: F/L cell ratio 8.7; loop wall-time ratio F/L ~ 12 (median of 2 reps; 11-14 over
rep pairs); FMR wall-time ratio F/L 54 (one run each). The FMR gain is larger than the cell
ratio because the 0.2 nm cells add a z-exchange field of order 2A/(mu0 Ms dz^2) ~ 600 T that
limits the explicit RK45 step (mean dt 3.5e-15 s on F vs 1.5e-13 s on L, 6.7e-14 s on C). In the
loop the gain comes mainly from BB step counts (F 481524 vs L 51195), not cost per step: on this
small in-plane mesh (24 x 24) F costs only ~1.1-1.3 ms per BB step vs ~0.8-1.1 ms for L, and the
layered engine (L, 3 layers) is slower per step than the uniform engine on C (5 layers,
~0.7 ms). **L is not faster than C**; its advantage over C is accuracy at the same cost.

### Noise floor (`results/noise/`, untimed, `run_noise.sh`)

Changing the numerical settings on the same grid (vs the production value):

| change | L | C | F |
|---|---|---|---|
| stop_max_dm 1e-6 (default) | +0.04 / -0.04 | +0.04 / 0 | **+0.94 / -0.78** |
| stop_max_dm 1e-7 | 0 / 0 | 0 / 0 | +0.08 / -0.04 |
| field step 5 mT (dm 1e-8) | 0 / 0 | 0 / 0 | 0 / 0 |
| FMR rtol 1e-5, atol 1e-7 | +4 kHz | +0.7 kHz | not run (cost) |

(entries: dH_sw+ / dH_sw- in mT.) Bisection bracket 0.039 mT. The noise floor of the switching
fields at the production settings is therefore ~0.04-0.08 mT (one or two brackets), of the stray
field < 1e-4 mT, and of f_FMR ~0.1 MHz (the fit standard error on L; 0.015 MHz on F).
**L - F differences (0.02-0.08 mT, 0.13 MHz) are at the noise floor; C - F differences are
200-500x above it.**

User-perspective note: with the default `MinimizeBBOptions()` (stop_max_dm 1e-6), F - the grid a
mumax3-style user would have to build - is itself off by ~0.9 mT in the switching fields, more
than ten times the L - F difference; it needs 1e-8 (5.6x more wall time, untimed runs 134 s vs
747 s) to converge, while L and C are converged at the default.

### Load during the timed runs (`results/bench/`)

The local PC never reaches the bench_guard idle threshold (campus security software). Lock record
(`lock.txt`): waited 10 min (13:13-13:25 KST) with CPU 25-52 % from ASDSvc (V3), GsAgent/GsNarSvc,
TiWorker, svchost and rclone; then `acquire --force` at 13:25:03 (no other project held a lock),
released at 14:26 after `idle_after.txt`. GPU idle throughout (0-9 %). Samples every ~3 min
(`load_during.txt`) show, besides the benchmark (8 threads), foreign load of ~0.5-1.7 cores
(ASDSvc, GsNarSvc, GoogleDriveFS, CrossDeviceService, svchost, VS BackgroundDownload) and
rclone sync bursts up to 6.4 cores every 5 min. Repetition spread is 11-28 % (L 55 vs 40 s),
so wall times are good to ~30 %; the ratios quoted (12x, 54x) are far larger than that.

## Pitfalls met while building this example

1. **BB relaxation through a switching event can stall in a split state.** With a plain sign test
   (`<mz_free>` changes sign) the first version accepted a relaxation that ended at
   `<mz_free>` = +0.0097 with the reference layer split into two domains (`<mz_ref>` = 0.007, L at
   dm 1e-7) as "not switched" and continued the bisection from it, giving H_sw- 2.2 mT off. This is
   a steepest-descent artifact (a large BB step during the free-layer reversal nucleates a domain
   in the 10 T reference layer), not a layered-grid effect: it also occurred once on C. Fix:
   `left_branch` (free `<mz>` must stay beyond +-0.5 and the reference `<mz>` above 0.99). In the
   production runs 2 post-switch states on L (0 on C/F) had a split reference layer; they lie past
   the switching field and are not used as starting points. All accepted states have reference
   `<mz>` >= 0.99998.
2. **Building the layer list**: a first draft decided "uniform or layered" with
   `np.allclose(dz, dz[0])`, whose default `atol = 1e-8` treats any nanometre thicknesses as equal
   and silently built a uniform 1.2 nm grid. Use a relative test (`atol=0`), or always call
   `StructuredGrid.layered` (equal thicknesses give the ordinary uniform grid anyway).
3. Per-cell Ms with `DemagField.set_material_field` works on the layered CPU engine:
   `check_percell_ms.py` (uniform m, disk-masked reference layer) gives a free-layer centre field
   of 77.1103306550 mT on L vs 77.1103306530 mT for the F sub-layer average (rel. 3e-11), and the
   on-axis analytic cylinder field is 75.8-77.0 mT across the free layer. The GPU layered engine supports uniform Ms only, so this example (Ms = 0 spacer and
   outside the disk) is CPU-only.

## What this example does not show

* Only one stack and one in-plane mesh (2 nm, 48 nm disk); no in-plane convergence study (not
  needed for the L/C/F comparison, which shares the in-plane mesh, but the absolute H_sw values
  are mesh-dependent).
* The quasi-static loop is a T = 0 BB-minimizer loop (instability fields), not an LLG or
  finite-temperature switching experiment.
* No GPU run (per-cell Ms is not supported by the GPU layered demag) and no mumax3 run (mumax3
  cannot represent L; F and C are representable but were not run there).
* FMR uses the default RK45 tolerances; the F tight-tolerance check was skipped for cost.
* Wall times were measured under background load (see above) on one machine.

## Files

| file | content |
|---|---|
| `lstack.py` | model: grids, per-cell materials, field terms, helpers |
| `run_loop.py` | loop + stray field for one grid -> `result_<grid><tag>.json`, `loop_*.csv`, maps `.npy` |
| `run_fmr.py` | ringdown FMR for one grid -> `fmr_<grid><tag>.json/.csv` |
| `run_bench.sh` | timed production runs under the bench_guard lock -> `results/bench/` |
| `run_noise.sh` | convergence runs -> `results/noise/` |
| `summarize.py` | -> `results/summary.json`, `results/summary.csv` |
| `make_figure.py` | -> `results/layered_stack_example.png` (loops; stray-field line cut) |
| `check_percell_ms.py` | per-cell Ms on the layered CPU demag vs fine-grid average |

Reproduce (Git Bash, repo root): `bash benchmarks/layered_stack_example/run_bench.sh`,
`bash benchmarks/layered_stack_example/run_noise.sh`, then `py -3.13 summarize.py` and
`py -3.13 make_figure.py` in this folder. `py -3.13` resolves to a local Anaconda Python 3.13
(Python 3.13.5) on this PC.

**Repository copy.** The 15 MB ringdown trace `results/bench/fmr_F.csv` is stored compressed as
`results/bench/fmr_F.csv.gz` (`gunzip -k` to restore); the machine-specific `fftw_wisdom.dat` is not committed.
