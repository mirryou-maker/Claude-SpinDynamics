# Non-uniform layer thickness along z ("Method A")

Status: implemented (CPU `LayeredDemagField`, GPU `LayeredDemagFieldGPU`, drop-in through
`DemagField` / `DemagFieldGPU`; replica batching through `BatchedLLGGPU` / `BatchedDemagGPU`, §3.2;
far-field kernel switch shared by all demag paths, §4). Tests: `tests/test_layered.cpp`,
`tests/test_layered_dynamics.cpp`, `tests/test_layered_gpu.cpp`, `tests/test_layered_batched_gpu.cpp`,
`tests/test_demag_farfield.cpp`, `tests/python/test_layered.py`.
Numpy reference / first verification: `prototypes/layered_demag/`; far-field measurements:
`prototypes/demag_farfield/`.

## 1. Model

The grid is uniform in-plane (`dx`, `dy`, `nx × ny` cells) and has `nz` layers of thickness
`t_k` along z (`StructuredGrid(nx, ny, dx, dy, {t_0, …, t_{nz-1}})`). Layer k occupies
`[z_k, z_k + t_k]`, `z_0 = 0`, `z_{k+1} = z_k + t_k`. Cells are boxes `dx × dy × t_k`;
`V_k = dx·dy·t_k`.

### 1.1 Demagnetising field

    H_k(r) = − Σ_l N^{kl}(r − r') · M_l(r')

`N^{kl}` is the exact cell-averaged tensor between a target box of layer k and a source box of
layer l (Newell, Williams & Dunlop 1993) generalised to unequal boxes. Per axis the double
integral over a target interval of length `a` and a source interval of length `b` at lower-corner
offset `X` is `G(X) − G(X+a) − G(X−b) + G(X+a−b)`; for `a = b` this is Newell's second difference.
The product over the three axes is the existing 64-term alternating sum of `src/demag.cpp`
(`nxx`/`nxy`, antiderivatives `newell_f`/`newell_g`), with the z arguments replaced by
differences of layer boundaries

    z(ic, ig) = z_edge[k + ic] − z_edge[l + ig],   ic, ig ∈ {0, 1},

and normalisation `1 / (4π dx dy t_k)` (target volume). In-plane arguments remain integer
multiples `(i + ia − id)·dx`, exactly as in the uniform code.

**Far-field switch (all demag kernels since 2026-12; see §4).** The 64-term sum cancels terms of size `~R³` down to a
result of size `~V_t V_s / R³`; in double precision it loses all significant digits at a few
hundred cells (measured below). For pairs with centre distance
`ρ = |r_c| / max(dx, dy, t_k, t_l) ≥ 8` the tensor is instead obtained by Gauss–Legendre
quadrature of the point-dipole kernel `(δ_ab/r³ − 3 r_a r_b / r⁵)/4π` over the two boxes. The
6-D box–box integral is reduced exactly to a 3-D sum: per axis,
`(1/a)∫₀ᵃdu∫₀ᵇdv F(X+u−v) = ∫ F(X+s) w(s) ds` with the piecewise-linear overlap weight
`w(s) = |[0,a] ∩ [s,s+b]|/a` (breakpoints `−b, min(0,a−b), max(0,a−b), a`); GL with `n` nodes on
each linear piece (`n = 5` for `ρ < 24`, `4` for `ρ < 64`, `3` beyond) — at most 15 nodes per axis.
One shared implementation, `include/micromag/demag_tensor.hpp` (`demag_ff::quadrature`,
`__host__ __device__`), is used by the layered builder, `DemagField`, `DemagFieldGPU` (device
precompute), `BatchedDemagGPU` and `DemagFieldPeriodic(GPU)` (§4).
`LayeredDemagOptions::far_field_rho` defaults to the global `demag_far_field_rho()` (8);
`0` disables the switch (pure Newell).

### 1.2 Algorithm and storage

* In-plane zero padding to `2nx × 2ny`, 2-D real FFTs (`r2c`, output `(2ny) × (nx+1)`), one
  batched plan over the `3·nz` (component, layer) planes.
* Layer pairs in Fourier space: `Ĥ_k = − Σ_l K̂^{kl} · M̂_l`.
* In-plane parities (boxes share `dx`, `dy`): `N_xx, N_yy, N_zz` even/even, `N_xy` odd/odd,
  `N_xz` odd(x)/even(y), `N_yz` even(x)/odd(y). Hence `K̂_xx, K̂_yy, K̂_zz, K̂_xy` are real and
  `K̂_xz, K̂_yz` purely imaginary: each component is stored as one real array.
* Reciprocity `t_k N^{kl}(r) = t_l N^{lk}(−r)` ⇒ only the `nz(nz+1)/2` pairs `k ≤ l` are stored;
  for `k > l`, `K̂^{kl} = (t_l/t_k) K̂^{lk}` with the (odd) `xz`, `yz` components negated.
* Kernel: built once on the CPU (`build_layered_demag_kernel`, OpenMP over in-plane offsets,
  FFTW), shared by CPU and GPU; the GPU uploads it as `GReal` (float or double).

Cost per field evaluation: `6·nz` 2-D FFTs of size `4·nx·ny` plus `nz²·(4nx·ny/2)` 3×3 complex
multiply-adds. Kernel memory: `3·nz(nz+1)·(nx+1)·2ny` reals (`nz(nz+1)/2` pairs × 6 components).
The uniform 3-D path needs 6 FFTs of size `8·nx·ny·nz_fine`; for a stack whose thinnest layer
forces a fine uniform `dz`, the layered path replaces `nz_fine` by the number of physical layers.

GPU (`LayeredDemagFieldGPU`): `memset` + scatter kernel, one batched 2-D R2C/D2Z cuFFT
(batch `3·nz`), one MAC kernel (thread per `(k, q)`, loop over `l`), one batched C2R/Z2D, one
gather-add kernel into `d_H_out`. Works with all GPU integrators through `IDemagGPU`
(`accumulate_gpu_ptr`, `set_stream`). Uniform `Ms` only on GPU (as for `DemagFieldGPU`); the CPU
path honours a `MaterialField3D` per-cell `Ms`.

### 1.3 Exchange (z part)

Energy-consistent flux form (in-plane unchanged):

    H_k += (2A / μ0 Ms) · [ (m_{k+1} − m_k)/h_{k+½} − (m_k − m_{k−1})/h_{k−½} ] / t_k,
    h_{k±½} = (t_k + t_{k±1}) / 2,

i.e. z-bond coefficients `1/(t_k h_{k±½})` replacing `1/dz²`. Energy: in-plane bonds weigh `V_k`,
z bonds `dx·dy·h_{k+½}`; then `H_i = −(1/μ0 Ms V_i) ∂E/∂m_i` exactly. Per-cell A (harmonic
mean), masks, region maps and inter-region couplings work unchanged. GPU: the per-layer
coefficients go through the general exchange kernel (`ExchangeFieldGPU::has_geometry()` is true
on a layered grid, which disables the integrators' fused uniform-`dz` kernel).

### 1.4 Thermal field

`σ_k = sqrt(2 α k_B T / (μ0² Ms γ0 V_k Δt)) ∝ 1/sqrt(t_k)`: CPU `ThermalField` draws layer k
with `σ_k` (`ThermalField::sigma_layer`); `HeunIntegratorGPU` scales its cuRAND noise by
`sqrt(t_0/t_k)` per layer; `DepondtMertensGPU` multiplies the Philox noise by the same factor.

## 2. Feature support on a layered grid

| Supported | Notes |
| --- | --- |
| `DemagField`, `DemagFieldGPU` | delegate to the layered engines; all CPU/GPU integrators, `RelaxGPU`, `MinimizeGPU` (volume-weighted line-search energy) |
| `ExchangeField`, `ExchangeFieldGPU` | z flux form; Neumann and periodic BC; per-cell A, mask, regions |
| Zeeman, uniaxial, cubic anisotropy, spatial Zeeman, RKKY, magnetoelastic, interfacial DMI (CPU+GPU) | local / in-plane only; energies use `V_k` |
| `ThermalField`, Heun GPU, Depondt GPU | `σ ∝ 1/sqrt(t_k)` |
| Slonczewski STT, SOT | use the user-given free-layer thickness, not the grid |
| `mean_magnetization` (C++ and Python) | thickness-weighted |
| geometry shapes, `voronoi_grains`, two-domain init | use true layer centres |
| `write_vtk_legacy` | writes `RECTILINEAR_GRID` with the true z centres |
| `BatchedLLGGPU`, `BatchedDemagGPU` (replica batching) | §3.2: z exchange flux form, σ_k ∝ 1/sqrt(t_k), batched layered demag; `get_avg_m` thickness-weighted |

| Rejected (`std::invalid_argument`, Python `ValueError`) | Reason |
| --- | --- |
| `BulkDMIField(GPU)`, `ZhangLiSTT(GPU)` | need ∂m/∂z (not generalised) |
| `SurfaceAnisotropyField(GPU)` | uses a single cell thickness |
| `DemagFieldPeriodic(GPU)` | uniform-z periodic kernel |
| `MFMImage` | uniform-z stray-field kernel |
| `save_ovf` | OVF 2.0 rectangular mesh has one `zstepsize` |

`grid.dz()` and `grid.cell_volume()` throw `std::logic_error` on a layered grid, so any path not
listed fails loudly (Python helpers that read `grid.dz` raise `RuntimeError`). The `.mx3` runner
only builds uniform grids.

## 3. Verification (measured, double precision unless noted)

| Test | Quantity | Result |
| --- | --- | --- |
| T1 equal thickness, 12×9×4 | layered vs `DemagField`, max\|ΔH\|/max\|H\|: both pure Newell / both default switch | **6.4e-13 / 3.0e-13** |
| T2 layers (1,3,2,1)×0.8 nm, 10×8 | layered vs sub-layer average of fine uniform grid: field / energy | **1.6e-12 / 1.6e-14** |
| T2b layers (5,1,2)×0.6 nm, 7×11, dx≠dy | field / energy | **2.4e-13 / 1.4e-14** |
| T3 40×24×7.7 nm prism, 4 unequal layers | volume-averaged N vs Aharoni (1998), max abs err | **5.8e-15** (trace − 1 = −3.3e-15) |
| T4 reciprocity, near pairs (pure Newell) | max rel | **9.3e-13** |
| T4 reciprocity, all pairs (production tensor) | max rel (Newell cancellation just inside ρ = 8) | 2.1e-10 |
| T4 bilinear form ⟨M1, H(M2)⟩_V − ⟨M2, H(M1)⟩_V | rel | 7.9e-18 |
| Far field, pair tensor vs 6-D Gauss reference (R = 12…256 cells; dx/t = 1/1, 1/3:1, 4/1, 5/0.3) | production tensor, max rel | **≤ 6.8e-14** (Newell-only cells ρ<8: 4e-10) |
| ″ | plain 64-term Newell at R = 128 / 256 cells | 8.6e-4–0.38 / 0.047–31 (×element) |
| ″ | point dipole at R = 256 | 6e-11 (cube) – 3e-5 (flat cells) |
| 256×256×2 equal thickness | layered default vs uniform `DemagField` default (both switched), max\|ΔH\|/max\|H\| | **1.6e-13** (random m), **1.4e-13** (uniform m) |
| ″ | layered default vs uniform legacy (pure Newell) | 9.8e-7 (random m), 3.0e-8 (uniform m) |
| ″ | layered pure-Newell vs uniform legacy (both cancellation-limited) | 1.7e-8 |
| Exchange gradient | `H = −∂E/∂m /(μ0 Ms V)` (FD), max rel / Σ e V vs E | 1.9e-8 (FD-limited) / 4.4e-16 |
| Bloch wall, alternating 1:3 mesh | θ err / σ err at n = 64, 128, 256; order (n 128→256) | 0.199, 1.45e-2, 1.40e-3 / 7.6e-3, 1.85e-3, 4.6e-4; σ order 2.01 |
| Bloch wall, smooth graded mesh | θ err / σ err; order | 1.23e-3, 2.95e-4, 7.23e-5 / 1.41e-3, 3.49e-4, 8.70e-5; 2.00–2.06 |
| Thermal σ per layer (1 nm, 3 nm) | CPU empirical σ_0/σ_1 (theory √3 = 1.7321) | 1.7307; each σ_k within 0.2 % |
| Dynamics, 4 nm Py, RK45, 0.2 ns, 32×16×4 nm, ref uniform dz = 0.25 nm | max_t \|⟨m⟩−⟨m⟩_ref\|: layered (3,1) / layered (1.5,1.5,0.5,0.5) / uniform dz=1 / uniform dz=0.5 | 1.28e-2 / 2.93e-3 / 1.82e-3 / 3.61e-4 |
| Dynamics, 8×4×5 nm, ref uniform dz = 0.5 nm | layered (3,1) / layered refined / uniform dz=1 | 3.81e-3 / 8.34e-4 / 5.03e-4 |

GPU results: see §3.1.

### 3.1 GPU

RTX 5060 Ti, CUDA 13.2, double (`windows-msvc-cuda`):

| Test | Result |
| --- | --- |
| `DemagFieldGPU` (layered) vs CPU `DemagField` (layered), 13×10, 4 layers: field / energy | 3.2e-16 / 0 |
| T1 `LayeredDemagFieldGPU` on a uniform grid vs uniform `DemagFieldGPU` (both default switch) | ≤ 1e-11 (test bound) |
| Uniform `DemagFieldGPU` vs CPU `DemagField`, 192×128×1 (4,4,1 nm), random m: switched / legacy kernels | **1.2e-12** / 1.5e-7 (legacy: device vs host rounding of the cancelling Newell sum) |
| T2 layers (1,3,2,1)×0.8 nm vs fine uniform GPU grid, sub-layer average | 1.6e-12 |
| `ExchangeFieldGPU` vs CPU flux form, 5 unequal layers, Neumann / periodic | 1.8e-16 / 2.2e-16 |
| RK4 GPU (fixed-field overload) vs CPU RK4, 3+1 nm stack 16×8, 2000 steps (40 ps): max\|Δm\| | 1.3e-15 |
| RK45 GPU (FieldSumGPU) vs CPU RK45, ~0.1 ns: ⟨m⟩ | identical to 6 digits |
| Heun GPU / Depondt GPU thermal: transverse one-step std ratio layer 1 nm / 3 nm (theory √3 = 1.732; ±1.6 % sampling) | 1.704 / 1.711 |
| `MinimizeGPU` on a layered grid | smoke only (runs; same as the equivalent uniform grid) |

`windows-msvc-cuda-f32` (GReal = float): builds; all 7 non-smoke [gpu][layered] tests pass (demag GPU vs CPU 2.1e-7, T1 1.6e-7, T2 2.4e-7, exchange 5e-8, RK4 40 ps max|dm| 3.6e-7).

### 3.2 Replica batching on layered grids (`BatchedLLGGPU`, `BatchedDemagGPU`)

* `BatchedDemagGPU(grid, R, force_layered = false)`: a layered grid (or `force_layered`) selects
  `LayeredDemagGPUEngine` — the `LayeredDemagFieldGPU` pipeline generalised to R replicas
  (`[R][3][N]` state, planes `[(r·3 + c)·nz + k]`, one batched 2-D cuFFT with batch `3·nz·R`, one MAC
  launch over `(r, k, q)` with the shared `nz(nz+1)/2`-pair kernel, `H_k = −Σ_l K^{kl} M_l`).
  `LayeredDemagFieldGPU` now runs the same engine with R = 1, so the single and batched paths are
  one implementation. `field_host(m, Ms)` is a synchronous host helper (tests).
* `BatchedLLGGPU`: per-layer exchange z-coefficients `2A/(μ0 Ms t_k h_{k±½})` (Neumann; equal to
  `2A/(μ0 Ms dz²)` on a uniform grid, bitwise), per-layer cell volume `V_k` in the thermal σ,
  `enable_demag(force_layered = false)`, thickness-weighted `get_avg_m`. Anisotropy, Zeeman and the
  STT (`cfg.d_free`) are unchanged; there are no z-derivative terms in this engine.
* Python: `mm.BatchedLLGGPU(R, mm.StructuredGrid.layered(...), cfg, dt)`,
  `b.enable_demag(force_layered=False)`.

Tests (`tests/test_layered_batched_gpu.cpp`, RTX 5060 Ti, double):

| Test | Result |
| --- | --- |
| (i) R = 1 batched vs `DepondtMertensGPU` (ExchangeFieldGPU flux form + Uniaxial + Zeeman [+ `DemagFieldGPU` layered]), layers (1, 3, 2) nm, 6×5, 1000 steps, T = 0: max\|Δm\| | 1.2e-15 (no demag), 1.6e-15 (demag) |
| (ii) equal-thickness layered grid vs uniform grid (same path by construction), 500 steps, R = 3, demag | 0 (bitwise) |
| (ii) layered demag engine forced on a uniform grid vs the uniform 3-D engine, same run: max\|Δm\| | 4.2e-15 |
| (iii) batched layered demag (R = 4, layers 0.6/2/1/3 nm, 9×7) vs `LayeredDemagFieldGPU` per replica, max\|ΔH\|/max\|H\| | 0 (bitwise) |
| (iv) thermal one-step transverse std ratio, layer 1 nm / 3 nm, R = 64 × 256 cells per layer (theory √3 = 1.7321, 1σ sampling 0.8 %) | 1.7133 (−1.1 %) |
| (v) P_sw(0.3 ns) vs J, R = 128, T = 300 K, demag on, 12×12 nm² free layer 3 nm thick: layers (1, 2) nm vs uniform 1 nm × 3 (`[.slow]`) | J = 5e11 / 8e11 / 1.2e12 A/m²: layered 0.094 / 0.422 / 0.945, uniform 0.195 / 0.516 / 0.867 (\|Δ\|/σ_binomial = 2.3 / 1.5 / 2.1; bound 3.5) |

On (v): each point is within the bound, but the deviations share a sign pattern (the layered curve is
steeper; χ² ≈ 12 for 3 points). Both runs are discretisations of the same continuum problem, and the
2 nm macro-layer carries half the thermal degrees of freedom of the two 1 nm layers it replaces, so
a small genuine mesh difference in a thermally activated switching probability is expected; the
deterministic equivalences (i)–(iii) are exact. Not resolved further (more seeds / a finer
reference mesh would be needed; runs take minutes each on the shared GPU).

## 4. Far-field accuracy of the demag kernels (all paths, 2026-12)

**Finding.** The 64-term Newell sum cancels terms of size `~R³` (in cell units) down to a result of
size `~V/4πR³`, so its relative error grows roughly as `R⁶ ε`, and faster for elongated cells.

**Fix.** Every kernel builder now uses the same pair-tensor rule (`include/micromag/demag_tensor.hpp`):
exact Newell for `ρ = |r_c| / max(cell dims) < 8`, overlap-weighted Gauss–Legendre quadrature of the
dipole kernel (§1.1) beyond. One implementation (`demag_ff::quadrature`, `__host__ __device__`) serves

| Path | Where the switch is applied |
| --- | --- |
| `DemagField` (CPU, open BC) | `uniform_kernel_octant` → `precompute_kernel` (now OpenMP over offsets) |
| `DemagFieldGPU` | device precompute kernels `fill_diag_gpu` / `fill_offdiag_gpu` call the same inline function |
| `BatchedDemagGPU` (uniform engine) | `uniform_kernel_octant` (host) |
| `DemagFieldPeriodic`, `DemagFieldPeriodicGPU` | `periodic_kernel_real`: every image term (`±n_rep` periods away, i.e. up to `~2.5 L`) is a far pair, so the image sum needs the switch as much as the open-BC kernel |
| Layered (`LayeredDemagField(GPU)`, batched layered) | `layered_pair_tensor` (unchanged rule, now calling the shared function) |

The Newell branch is bitwise the legacy value (`DemagField::nxx/nxy`, or the device `gpu_nxx/gpu_nxy`).
**Old behaviour:** `set_demag_far_field_rho(0)` (C++ / Python `mm.set_demag_far_field_rho(0)`) or
the environment variable `MICROMAG_DEMAG_FAR_FIELD_RHO=0` makes every kernel built afterwards pure
Newell (legacy). The value is read at construction (`DemagField::far_field_rho()` reports it).

**Side finding (periodic GPU).** `DemagFieldPeriodicGPU` carried its own copy of the Newell
antiderivatives in which the `g(x,y,z)` terms `−z y²/2·atan(xz/(y r))` and `−z x²/2·atan(yz/(x r))`
were guarded by `y > 0` / `x > 0` instead of `|y| > 0` / `|x| > 0`, dropping them at negative
minimum-image offsets (e.g. `N_xy` at offset (−2,−3,1): 6.5e-3 instead of 1.95e-3). The off-diagonal
periodic GPU kernel was therefore wrong; the old GPU-vs-CPU tests passed only because their
tolerances were 1e4–5e4 A/m. Both periodic classes now use the shared `periodic_kernel_real`; the
double-build tolerances are tightened to 1e-5 A/m / 1e-11 (energy).

### 4.1 Per-element error vs distance

`max_c |T_c − T_ref| / max_c |T_ref|`, worst over three directions per distance; reference = 6-D
box–box dipole integral reduced exactly to 3-D (overlap weights) and integrated with composite GL
(6 × 24 nodes per linear piece) in numpy (`prototypes/demag_farfield/measure_farfield.py`,
`farfield_kernel.json`). ρ = 1 rows (touching boxes) are omitted: the reference is not valid there.

| cell (dx/dy/dz) | ρ = 2 | 4 | 7 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cubic 5/5/5 nm, legacy | 1.4e-13 | 4.1e-12 | 1.4e-10 | 1.5e-10 | 5.2e-9 | 8.2e-7 | 3.5e-5 | 4.2e-3 | 0.13 | 5.8 |
| cubic, **new** | 1.4e-13 | 4.1e-12 | 1.4e-10 | **2.8e-13** | 2.6e-15 | 1.2e-14 | 2.7e-13 | 6.5e-15 | 1.1e-15 | 1.1e-15 |
| SP#4 2.5/2.5/3 nm, legacy | 1.3e-13 | 7.9e-12 | 2.1e-10 | 2.6e-10 | 2.7e-8 | 1.0e-6 | 1.6e-4 | 9.2e-3 | 0.25 | 28 |
| SP#4, **new** | 1.3e-13 | 7.9e-12 | 2.1e-10 | **3.2e-13** | 1.2e-15 | 5.0e-15 | 4.0e-13 | 4.7e-15 | 1.4e-15 | 2.0e-15 |
| flat 5/5/0.3 nm, legacy | 4.9e-11 | 1.4e-9 | 1.6e-8 | 3.1e-8 | 2.1e-6 | 1.0e-4 | 1.5e-2 | 0.51 | 26 | 3.3e3 |
| flat, **new** | 4.9e-11 | 1.4e-9 | 1.6e-8 | **5.6e-13** | 1.8e-15 | 6.2e-15 | 5.0e-13 | 7.6e-15 | 7.3e-16 | 2.4e-15 |
| tall 1/1/4 nm, legacy | 2.1e-11 | 6.2e-10 | 3.2e-8 | 3.1e-8 | 2.1e-6 | 1.8e-4 | 8.0e-3 | 0.36 | 54 | 1.7e3 |
| tall, **new** | 2.1e-11 | 6.2e-10 | 3.2e-8 | 1.5e-8 ¹ | 1.2e-15 | 2.9e-15 | 2.3e-13 | 5.6e-15 | 8.7e-16 | 2.4e-15 |

¹ the ρ ≈ 8 sample of this row includes an offset that rounds to ρ < 8 (Newell branch).
Beyond the switch the production tensor is ≤ 5e-13 everywhere (worst at ρ ≈ 64, where n drops to 3).
The remaining error is the Newell branch just inside ρ = 8: ≤ 2.6e-10 for cubic/SP#4 cells and
≤ 3e-8 for elongated cells (aspect 4–17); this is also the size of the kernel jump at the switch
(`[farfield]` continuity test). A smaller switch radius for elongated cells would reduce it further
(not done).

### 4.2 Field impact (old vs new kernel, CPU double)

`max|H_new − H_legacy| / max|H_new|` (`farfield_field.json`; Permalloy `Ms = 8.6e5 A/m`). Because
the new kernel is accurate to ~1e-13, this is the legacy kernel's own error.

| grid (cells, cell size) | uniform m (x) | random m |
| --- | --- | --- |
| SP#4 200×50×1 (2.5, 2.5, 3 nm) | 1.8e-9 | 2.4e-8 |
| film 256×256×1 (4, 4, 1 nm) | 8.7e-8 | 1.6e-6 |
| film 512×512×1 (4, 4, 1 nm) | 8.4e-7 | 2.3e-5 |
| block 64×64×16 (2, 2, 2 nm) | 3.3e-10 | 4.2e-9 |
| layered test 256×256×2 (4, 4, 2 nm), layered default vs uniform legacy | 3.0e-8 | 9.8e-7 |
| ″ layered default vs uniform **new** | 1.4e-13 | 1.6e-13 |

### 4.3 Dynamics: µMAG SP#4

Field A, 200×50×1 cells of 2.5×2.5×3 nm, fixed-step RK4 dt = 0.05 ps, CPU double
(`prototypes/demag_farfield/sp4_farfield.py`, `sp4_farfield.json`):

| kernel | ⟨mx⟩(1 ns) | ⟨my⟩(1 ns) | ⟨mz⟩(1 ns) |
| --- | --- | --- | --- |
| legacy Newell | −0.98204517 | 0.02451467 | 0.03460396 |
| far-field switch | −0.98204518 | 0.02451467 | 0.03460396 |
| difference | −7.6e-10 | −3.0e-9 | 3.1e-10 |

max over the trajectory of `|Δ⟨m⟩|`: 1.0e-8 (x), 1.2e-8 (y), 2.4e-9 (z). SP#4-type results are
unchanged at every reported digit.

## 5. Limitations / not done

* Bulk DMI, Zhang–Li, surface anisotropy, periodic demag, MFM, OVF output: rejected.
* The Newell branch (ρ < 8) still carries up to ~3e-8 relative error per element for elongated
  cells (aspect 4–17) just inside the switch (§4.1); an aspect-dependent switch radius would remove it.
* GPU layered demag: uniform `Ms` only (as the uniform `DemagFieldGPU`).
* Pointwise the flux-form z-Laplacian is only first-order consistent across thickness jumps; the
  *solution* converges at second order (supraconvergence; Bloch-wall rows above).
* Kernel memory grows as `nz²`; intended for a few to a few tens of layers.
