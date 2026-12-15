# Claude-SpinDynamics — User Guide & Reference Manual

A GPU-accelerated micromagnetics simulator (C++20 / CUDA core + Python API) for
Landau–Lifshitz–Gilbert dynamics, spin torques, DMI, and the µMAG standard problems.

**Version 1.0**  |  Toolchain: MSVC (VS 2022/2026), CUDA 13.x, Python 3.13  |  License: GPLv3

> **Contents**
>
> **Part A — Getting started**
> 1. [What is Claude-SD & why use it](#1-what-is-claude-sd--why-use-it)
> 2. [Installation](#2-installation)
> 3. [Beginner guide](#3-beginner-guide)
> 4. [Advanced guide](#4-advanced-guide)
> 5. [Using & extending Claude-SD with Claude Code](#5-using--extending-claude-sd-with-claude-code)
>
> **Part B — Reference**
> 6. [Physical model](#6-physical-model)
> 7. [Numerical methods](#7-numerical-methods)
> 8. [Python API reference](#8-python-api-reference)
> 9. [µMAG validation](#9-µmag-validation)
> 10. [Performance benchmarks](#10-performance-benchmarks)
> 11. [Example gallery](#11-example-gallery)
> 12. [Troubleshooting](#12-troubleshooting)
>
> **Appendix**
> - [A. mumax3 `.mx3` API coverage](#appendix-a--mumax3-mx3-api-coverage)

---
---

# Part A — Getting started

## 1. What is Claude-SD & why use it

Claude-SD solves the LLG equation on a structured finite-difference grid:

```
dm/dt = -γ'µ₀ (m×H) - γ'αµ₀ m×(m×H),   γ' = γ₀/(1+α²)
```

with spin-torque terms (STT / SOT / Zhang–Li) added per integrator stage. It ships a
C++/CUDA engine and a thin `micromag` Python module. Full theory is in [Part B](#6-physical-model).

### Strengths (when Claude-SD is the right tool)

| Feature | Detail |
|---|---|
| **Double *and* single precision** | Unique among GPU micromagnetic codes — `f64` for reference-grade accuracy, `f32` for 4–6× Tensor-Core speed on Blackwell. (mumax3 / mumax+ / MuMax-CO are f32-only.) |
| **Two FFT backends** | cuFFT (best on small grids, CUDA-Graph replay) **and** VkFFT (faster on large 3D). Pick per problem. |
| **Fast on small problems** | At SP#4 (10 K cells) `f32` is 2.0–5.5× faster than mumax3 per field-eval, depending on the GPU and host. mumax3 is faster from 0.03–0.2 M cells on; the CUDA-Graph fork MuMax-CO is faster from 65 K cells on (RTX 5060 Ti). |
| **Native spin torques & DMI** | Slonczewski STT, Spin–Orbit Torque, Zhang–Li, bulk & interfacial DMI, RKKY, magnetoelastic, surface anisotropy — all GPU, all composable. (mumax3 has no native SOT.) |
| **Per-cell materials & geometry** | `MaterialField3D` (per-cell Ms/A/K/α/axis), `GeomMask`, `RegionMap` + inter-region exchange — on CPU **and** GPU. |
| **Auto integrator selection** | `recommend_integrator()` picks RK4 / RK45-DP / Heun / Depondt–Mertens / RelaxGPU / MinimizeBBGPU from α, T, goal, spin torque and a phase-error estimate, and returns the matching mumax3 call (`SetSolver(n)`, `Relax()`, `Minimize()`). |
| **µMAG-validated** | SP#1 (L_c), SP#2 (remanence), SP#3 (H_sw), SP#4 (switching), SP#5 (Zhang–Li). Cross-checked against mumax3 / mumax+ / MuMax-CO / OOMMF. |
| **Python + C++** | Script in Python (NumPy bridge, mx3 runner) or link the C++ library directly. |

### When to prefer another code

- **Huge 3D f32 production runs (≳1 M cells):** mumax3 / MuMax-CO are cuFFT-bound and edge ahead there.
- **Antiferromagnets / coupled elastodynamics in Python:** mumax+ is purpose-built for that.

Full numbers: `benchmarks/RESULTS_2026.md`. Feature comparison:

| Feature | Claude-SD | OOMMF | mumax3 | mumax+ |
|---|---|---|---|---|
| Language | C++20 / Python | C++ / Tcl | Go / CUDA | C++ / Python |
| GPU | Yes (CUDA) | No | Yes | Yes |
| Double precision (GPU) | **Yes** | — (CPU f64) | No | No |
| Two FFT backends (cuFFT+VkFFT) | **Yes** | No | No | No |
| Adaptive integrator (GPU) | Yes (DOPRI5) | No | Yes | Yes |
| Native SOT | **Yes** | No | No | Partial |
| Thermal (SLLG) on GPU | Yes | No | Yes | Yes |
| Python API | Yes | Partial | No (scripted) | Yes |

---

## 2. Installation

### 2.1 Prerequisites

- **OS / compiler:** Windows 11 + MSVC (presets target `Visual Studio 18 2026`; for VS 2022 edit the
  `"generator"` in `CMakePresets.json` to `Visual Studio 17 2022`). Linux + GCC/Clang also works with an
  equivalent CMake invocation.
- **CMake ≥ 3.24**, **vcpkg** at `C:/vcpkg` (triplet `x64-windows`), **Python 3.13** (NumPy, Matplotlib).
- **GPU build only:** NVIDIA CUDA Toolkit 13.x (cuFFT, cuRAND). Optional VkFFT at `C:/vkfft`.
- Dependencies pulled by vcpkg: FFTW3, pybind11, Catch2 v3.

### 2.2 CPU build (start here — no GPU needed)

```powershell
cmake --preset windows-msvc
cmake --build build/windows-msvc --config Release
ctest --preset windows-msvc            # 232 tests should pass
```

The Python module lands in `build/windows-msvc/python/` (CUDA = False).

#### macOS (Apple Silicon, CPU)
```bash
# Deps (Homebrew): brew install cmake ninja pkgconf fftw libomp pybind11
#                  python3 -m venv .venv && .venv/bin/pip install numpy pybind11 pytest
cmake --preset macos-clang
cmake --build build/macos-clang -j"$(sysctl -n hw.ncpu)"
./build/macos-clang/bin/unit_tests                      # all 242 pass (verified on M-series, AppleClang 21)
export PYTHONPATH=$PWD:$PWD/build/macos-clang/python    # then: python -c "import micromag"
```
AppleClang ships no OpenMP, so the preset points `OpenMP_ROOT` at Homebrew's
`libomp` and `CMAKE_PREFIX_PATH` / `PKG_CONFIG_PATH` at `/opt/homebrew` (edit
these for an Intel-Mac `/usr/local` prefix). **CPU only:** there is no GPU
backend on macOS -- the GPU path is CUDA, and Apple's Metal has no native fp64.
Harmless `ld: warning ... libomp ... built for newer version` messages may
appear when the Homebrew libomp is newer than the deployment target.

### 2.3 GPU build (CUDA required)

```powershell
cmake --preset windows-msvc-cuda
cmake --build build/windows-msvc-cuda --config Release
.\build\windows-msvc-cuda\bin\Release\unit_tests_gpu.exe   # 113 GPU tests
```

There are four CUDA presets — pick the precision/backend you need:

| Preset | Precision | FFT |
|---|---|---|
| `windows-msvc-cuda` | f64 | cuFFT |
| `windows-msvc-cuda-f32` | f32 | cuFFT |
| `windows-msvc-cuda-vkfft` | f64 | VkFFT |
| `windows-msvc-cuda-vkfft-f32` | f32 | VkFFT |

### 2.4 Using the Python module

```python
import os, sys
# GPU module needs the CUDA runtime DLLs on the search path FIRST:
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, r".../build/windows-msvc-cuda/python")
import micromag as mm
print(mm.cuda_available())   # True for a GPU build
```

> Tip: if your system Python's NumPy is broken, use a clean interpreter (e.g. Anaconda).

### 2.5 Choosing a build (CPU / GPU · precision · FFT backend)

Claude-SD ships one CPU build and four GPU variants. The build is fixed at **configure time** by a CMake
preset — precision and FFT backend are *not* run-time switches. Three independent axes decide it:

1. **Compute target** — CPU (FFTW) vs GPU (CUDA).
2. **Precision** — `float64` (default, reference-grade) vs `float32` (`MICROMAG_FLOAT32`, faster).
3. **FFT backend (GPU only)** — cuFFT (default) vs VkFFT (`MICROMAG_VKFFT`).

| Preset | Target | Precision | FFT | Needs |
|---|---|---|---|---|
| `windows-msvc` | **CPU** | f64 | FFTW | MSVC + vcpkg (no GPU) |
| `windows-msvc-debug` | CPU (Debug) | f64 | FFTW | same; for debugging |
| `windows-msvc-cuda` | **GPU** | f64 | cuFFT | CUDA 13.x + NVIDIA GPU |
| `windows-msvc-cuda-f32` | GPU | **f32** | cuFFT | — |
| `windows-msvc-cuda-vkfft` | GPU | f64 | **VkFFT** | VkFFT headers at `C:/vkfft` |
| `windows-msvc-cuda-vkfft-f32` | GPU | **f32** | **VkFFT** | VkFFT at `C:/vkfft` |

Build any of them with `cmake --preset <name>` then `cmake --build build/<name> --config Release`.
Executables land in `build/<name>/bin/Release/`, the Python module in `build/<name>/python/`. The four
CUDA builds use separate directories, so you can keep them side by side.

**Which one?**

| Situation | Preset | Why |
|---|---|---|
| No NVIDIA GPU / development / max portability | `windows-msvc` (CPU) | only FFTW + MSVC runtime; runs anywhere |
| GPU, need **reference accuracy** or topology-sensitive results (skyrmion charge *Q*, DMI near a phase boundary) | `windows-msvc-cuda` (f64 cuFFT) | double precision; the validation reference |
| GPU, fastest runs | `windows-msvc-cuda-f32` (f32 cuFFT) | fastest build at every size; cuFFT + CUDA-Graph is 2.0–5.5× faster than mumax3 at SP#4 |
| GPU, **large 3-D production** (≳0.1–0.5 M cells) | `windows-msvc-cuda-vkfft-f32` | VkFFT wins on big FFTs; f32 = 4–6× f64 on Blackwell |
| Large 3-D but need f64 accuracy | `windows-msvc-cuda-vkfft` | VkFFT for size, double precision |
| **Non-power-of-two** cell counts | either `*-vkfft*` | VkFFT handles non-pow2 better than cuFFT |
| Debugging a crash / asserts | `windows-msvc-debug` | unoptimized + checks |

Rule of thumb: **CPU** for portability/development/reference, **GPU** for production; **f64** for accuracy
(topology, near metastability), **f32** for speed at scale; **cuFFT** for small/power-of-two, **VkFFT** for
large-3-D / non-power-of-two.

#### Selecting the build from Python

Each build compiles its own `micromag` module into its own `build/<preset>/python/` directory. You "select"
a build by pointing `sys.path` at that directory (and, for GPU builds, adding the CUDA DLLs first).
Precision and FFT backend are baked in at compile time — there is no run-time flag.

```python
import os, sys

BUILD = "windows-msvc-cuda-f32"          # the build you compiled
ROOT  = r"D:/Claude-Code-R/Claude-SpinDynamics"

if "cuda" in BUILD:                       # GPU builds need the CUDA runtime DLLs FIRST
    os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, rf"{ROOT}/build/{BUILD}/python")

import micromag as mm
print(mm.cuda_available())                # True for any *-cuda* build, False for the CPU build
```

- To switch builds, point `sys.path` at a different `build/<preset>/python/` in a **fresh interpreter**
  (a module already imported stays loaded for that process).
- `mm.cuda_available()` confirms CPU vs GPU; the precision/FFT backend are whatever you compiled — they
  follow the build directory you selected (there is no `mm`-level switch).

**Performance & accuracy** (measured; full numbers in `benchmarks/RESULTS_2026.md`):

- CS `f32` (CUDA-Graph) is the fastest code only near 10 K cells. From 65 K cells on MuMax-CO (with its graph) is
  1.1–1.8× faster, and mumax3 is 1.1–1.7× faster from 0.2–0.3 M cells on (RTX 5060 Ti).
- `f32` is 4–6× faster than `f64` at large 3-D sizes but its relative error plateaus near 1e-6 — validate
  topology-sensitive observables (skyrmion charge *Q*) against an `f64` run.
- All builds reproduce the µMAG standard problems; they differ in speed and last-bit precision, not physics.

**Caveats:** GPU builds need an NVIDIA GPU + CUDA 13.x and `os.add_dll_directory(...)` before import; VkFFT
builds expect headers at `C:/vkfft` (`MICROMAG_VKFFT_PATH`); presets target VS 2026 (edit the generator for
VS 2022); `windows-msvc-debug` is CPU-only and not a performance build.

---

## 3. Beginner guide

### 3.1 Your first script — make a magnetization, save it

```python
import micromag as mm

grid = mm.StructuredGrid(nx=64, ny=64, nz=1, dx=4e-9, dy=4e-9, dz=4e-9)
m    = mm.VectorField3D(grid)
m.set_vortex(cx=grid.nx*grid.dx*0.5, cy=grid.ny*grid.dy*0.5, core_radius=12e-9)
mm.write_vtk_legacy("vortex.vtk", m, "m")     # open in ParaView
```

### 3.2 Your first dynamics — relax a thin film (GPU)

```python
import micromag as mm

g   = mm.StructuredGrid(200, 50, 1, 2.5e-9, 2.5e-9, 3e-9)   # SP#4 geometry
mat = mm.Material.permalloy()                                # Ms, A, α presets

m0 = mm.VectorField3D(g); m0.set_uniform(mm.Vec3(1, 0.1, 0)); m0.normalize()

demag  = mm.DemagFieldGPU(g)
exch   = mm.ExchangeFieldGPU(g)
zeeman = mm.ZeemanFieldGPU(g, mm.Vec3(-19576, 3422, 0))    # SP#4 field A: (-24.6, 4.3, 0) mT in A/m

rk4 = mm.RK4IntegratorGPU(g, dt=5e-14)
rk4.upload(m0)
for _ in range(2000):
    rk4.step(mat, demag, exch, zeeman)        # all GPU, zero PCIe per step
rk4.download(m0)

mx, my, mz = mm.mean_magnetization(m0)
print(f"<mx>={mx:.4f}  <my>={my:.4f}  <mz>={mz:.4f}")
```

### 3.3 Let the library pick the integrator

```python
rec = mm.recommend_integrator(mat, T_K=0, goal="dynamics", dt=5e-13)
print(rec["integrator"], "—", rec["reason"])
```

- `T_K > 0` → **HeunIntegratorGPU** (stochastic LLG, mandatory at finite T)
- low damping, T = 0 → **RK45IntegratorGPU** (adaptive, fewest steps)
- relaxation / high damping → **HeunIntegratorGPU** (2× cheaper)

### 3.4 Visualize

```python
import numpy as np
arr = mm.to_numpy(m0)          # shape (nz, ny, nx, 3)
# matplotlib quiver / imshow of arr[0, :, :, 2] (the mz component)
```

**ParaView export.** `mm.save_paraview` writes a `.vtk` that ParaView opens directly, carrying the vector
`m` plus scalars `mx`/`my`/`mz`/`m_norm`/`q_topo` — so you can *Glyph* the spins, colour by `mz`, or
*Contour* `q_topo` to isolate a skyrmion. For a time series use `mm.save_paraview_series` (writes `.vtk`
frames + a `.pvd` collection ParaView animates):

```python
mm.save_paraview(m0, "state.vtk")                       # single state
mm.save_paraview_series(frames, "run", dt=5e-12)        # -> run.pvd (+ run_NNNN.vtk)
```

A runnable gallery is [`examples/paraview_gallery.py`](../examples/paraview_gallery.py) — Néel/Bloch
skyrmions, a Bloch domain wall, a two-domain wall, an SP#1 vortex, and a 3-D skyrmion tube. For each state it
writes the `.vtk` file **and** renders previews into `paraview_demo/`:

- **2-D previews** (`2d_<state>.png`) — `mz` colour + in-plane arrows; the domain-wall / two-domain views are
  cropped around the transition.
- **3-D renders** (`3d_<state>.png`), if [`pyvista`](https://pyvista.org) is installed (`pip install
  pyvista`) — glyph arrows coloured by `mz` with the `mz`=0 isosurface.
- **Thickness views for the tube** — `mz` on all 8 z-layers, the 8 slices stacked with the z-axis
  exaggerated, and the core `mz`=0 isosurface drawn as a column through the layers.

`pyvista` is an optional dependency: without it the `.vtk` export and 2-D previews still work (open the `.vtk`
in ParaView itself for full 3-D interaction — Glyph the `m` vector, colour by `mz`, Contour `q_topo`).

**Dynamics → ParaView time series.** [`examples/skyrmion_dynamics.py`](../examples/skyrmion_dynamics.py)
drives a DMI-stabilized Néel skyrmion with a spin–orbit torque; it captures the magnetization at a sequence
of times and writes `run.pvd` (+ `run_NNNN.vtk`) with `mm.save_paraview_series` — press **Play** in ParaView
to animate. The skyrmion translates, deflects transversely (skyrmion-Hall effect), and **deforms**
(round → teardrop → crescent) as it is pushed into a boundary; a snapshot montage and trajectory/`Q`/area
curves are rendered alongside.

**Adjusting the visualization — key ParaView parameters.** Open a `.vtk` in ParaView; the main controls are:

| Goal | ParaView filter / control | Key parameter |
|------|---------------------------|---------------|
| Spins as arrows | **Glyph** → Arrow | Orientation Array = `m`; **Scale Factor** (arrow length); **Glyph Mode** = *Uniform Spatial Distribution* or *Every Nth Point* + **Maximum Number of Sample Points** (arrow density) |
| Colour map | *Coloring* toolbar | field `mz` / `mx` / `my` / `m_norm` / `q_topo`; **Rescale** to −1…1; preset *Cool to Warm* (diverging) |
| Skyrmion core / wall | **Contour** | scalar `mz`, **Isosurface** value `0` (core boundary) — or contour `q_topo` |
| Slice a 3-D body | **Slice** | plane **Origin / Normal** |
| Exaggerate thickness | **Transform** | **Scale** = (1, 1, N) on the z-axis |
| Time series | open the `.pvd` | **Play** (animation / VCR controls) |

The same knobs are exposed for scripted (PyVista) rendering in
[`examples/paraview_gallery.py`](../examples/paraview_gallery.py): `glyph(..., factor=…, tolerance=…)`
(arrow size / density), `contour([iso], scalars=…)` (isosurface), and `set_scale(zscale=…)` (thickness
exaggeration).

> **Visualization credit.** The `.vtk` / `.pvd` files are **ParaView-native**, and the previews rendered into
> `paraview_demo/` are produced with **ParaView's VTK rendering engine via [PyVista](https://pyvista.org)**.
> Open the files in **ParaView** for full interactive control.

µMAG SP#4 and friends are pre-built apps: `sp4_gpu.exe`, `sp4_rk45_gpu.exe`, `bloch_dw.exe`.

---

## 4. Advanced guide

### 4.1 Composing many fields — `FieldSumGPU`

```python
exch  = mm.ExchangeFieldGPU(g)
dmi   = mm.InterfacialDMIFieldGPU(g, 3e-3)        # D = 3 mJ/m²
ani   = mm.UniaxialAnisotropyFieldGPU(g)
fields = mm.FieldSumGPU(); fields.add(exch); fields.add(dmi); fields.add(ani)

rk45 = mm.RK45IntegratorGPU(g)
rk45.upload(m0)
rk45.step(mat, demag, fields)          # adaptive DOPRI5, one call = one accepted step
```

All three GPU integrators (`RK4IntegratorGPU`, `RK45IntegratorGPU`, `HeunIntegratorGPU`)
and `RelaxGPU` accept a `FieldSumGPU`.

### 4.2 Spin torques (STT / SOT / Zhang–Li)

```python
sot     = mm.SpinOrbitTorqueGPU(g, 3e12, 0.35, 3e-9, mm.Vec3(0,1,0))  # J, P, thickness, σ̂
torques = mm.SpinTorqueSumGPU(); torques.add(sot)
heun    = mm.HeunIntegratorGPU(g, dt=5e-14, seed=0)
heun.step(mat, demag, fields, T_K=300.0, torques=torques)   # finite-T SLLG + SOT
```

### 4.3 Per-cell materials, geometry, regions

```python
matf = mm.MaterialField3D(g, mat)          # start uniform, then edit per cell
exch.set_material_field(matf)               # harmonic-mean A at grain boundaries
ani.set_material_field(matf)

mask_disk = mm.circle(g, ...)               # disk geometry (see mm.ellipse/rect/sphere/layer)
exch.set_mask(mask_disk)                     # 1 = magnet, 0 = vacuum; Neumann BC at the edge

rm = mm.RegionMap(g, 0)  # ...assign region IDs...
exch.set_region_map(rm)
exch.set_inter_exchange(0, 1, A_IEC=5e-12)   # explicit coupling across a region pair
```

`voronoi_grains()`, `poisson_disk_grains()`, and the shape factories (`ellipse`, `rect`,
`sphere`, `layer`, …) build geometries and grain structures quickly.

### 4.4 Relaxation & dynamics operators — which to use (and mumax3 parity)

Claude-SD offers three *dynamical integrators* and three *energy relaxers*. **They are not
interchangeable**, and choosing the wrong one silently changes the physics you get — most visibly
at a skyrmion phase boundary, where the operator choice, not the effective field, decides whether a
metastable texture survives. Pick from this table:

| Operator | Precession? | Gilbert damping used | Converges toward | Use it for |
|----------|-------------|----------------------|------------------|------------|
| `RK4IntegratorGPU`  | **yes** | `mat.alpha` | the *actual* LLG trajectory (fixed `dt`) | time-resolved dynamics, switching, FMR |
| `RK45IntegratorGPU` | **yes** | `mat.alpha` | the *actual* LLG trajectory (adaptive) | dynamics **and** faithful relaxation to a metastable state; low-α; fewest steps |
| `HeunIntegratorGPU` | **yes** | `mat.alpha` | a *stochastic* LLG trajectory | finite-temperature SLLG (thermal) |
| `RelaxGPU`     | **no** — damping-only descent | **`opts.alpha_relax`, *not* `mat.alpha`** | the nearest energy minimum, quickly | fast energy relaxation when you do **not** need a dynamically faithful path |
| `MinimizeGPU`  | **no** — steepest descent, energy line search | — (geometric descent) | the **nearest local minimum** (preserves the seed) | cleanest single-texture energy minimization |
| `MinimizeBBGPU` | **no** — Barzilai–Borwein steepest descent (mumax3 `Minimize()`) | — (geometric descent) | a nearby local minimum (non-monotone path) | fast minimization **near equilibrium**; float32 builds |

**The three energy relaxers compared** (all precession-free, none uses `mat.alpha`):

| | `RelaxGPU` | `MinimizeGPU` | `MinimizeBBGPU` (v1.3.0) |
|---|---|---|---|
| Algorithm | fixed-step Euler on the damping term, step ≤ ½ Euler limit | Euler step + energy line search (×1.2 / ×0.5) | Barzilai–Borwein steepest descent, Cayley update (Exl et al., *J. Appl. Phys.* **115**, 17D118 (2014)) |
| mumax3 counterpart | `Relax()` (operator; mumax3 uses adaptive RK23 + relative stop) | none | `Minimize()` (same algorithm) |
| Field evaluations / step | 1 | 2 (+ energy reductions, host sync every step) | 1 (+ one 5-double D2H) |
| Monotone in energy | yes (small step) | yes | **no** |
| Stop criterion | `max\|m×H\| < threshold` [A/m] | `max\|m×H\| < threshold` [A/m] | `max\|Δm\|` over the last `samples` steps `≤ stop_max_dm` (dimensionless; mumax3 `MinimizerStop`/`MinimizerSamples`) |
| float32 build | converges to a ~2–5 A/m noise floor | **stalls** (energy differences below float32 resolution) | converges (stop on Δm) |
| Masks / Ms = 0 | — | per-cell Ms weights the energy | m = 0 cells inert; `set_Ms_field` / `set_mask` exclude cells |
| CPU float64 reference | `relax()` | `minimize()` | `minimize_bb()` |

**Usage guidance.** Near equilibrium (a small field step in a sweep, settling a seeded texture, polishing a
relaxed state) use `MinimizeBBGPU`. **Far from equilibrium** (random start, right after a large field change)
**relax first, then minimize**: BB is non-monotone and from a far-away start it can end in a different local
minimum than the damped path. Use `MinimizeGPU` when you need a monotone descent that keeps a seeded topology
(float64 only). In `.mx3` scripts `minimize()` uses `MinimizeBBGPU` (GPU) or `minimize_bb()` (CPU) since
v1.3.0; `MinimizeMethod = "descent"` restores the previous behaviour (§4.6).

```python
bb = mm.MinimizeBBGPU(g)
o  = mm.MinimizeBBGPUOptions()      # stop_max_dm=1e-6, samples=10, h_init=mu0*1e-4 [m/A]
bb.upload(m0); steps = bb.run(mat, demag, fields, o); bb.download(m0)
print(bb.converged, bb.max_torque, bb.window_max_dm)
```

The BB step `h` has units m/A in Claude-SD (torque in A/m) versus 1/T in mumax3 (torque in T), so
`h_init = μ0 · 1e-4` reproduces mumax3's `1e-4`; the BB1/BB2 ratios carry their own units.

> **Gotchas that bite in practice**
> - **`RelaxGPU` ignores `mat.alpha`.** It is a pure Landau–Lifshitz *damping-only* descent driven by
>   `RelaxGPUOptions.alpha_relax` (default aggressive), with **no precession**. Setting `mat.alpha=0.05`
>   has *no effect* on it. Used as a stand-in for low-damping dynamics it will over-damp and can
>   **artificially annihilate a metastable skyrmion**.
> - **`MinimizeGPU` preserves the seed.** Being a steepest-descent minimizer it stops at the *nearest*
>   local minimum, so a seeded skyrmion is kept in *every* cell — even deep in the uniform region where
>   the ground state has no skyrmion. It therefore **over-states** the skyrmion-stable region. (This is
>   the correct behavior for a local minimizer; it is simply not a ground-state map.)
> - **For real low-α dynamics or a metastability map, use `RK4/RK45/Heun`** — only these integrate the
>   full LLG (precession + damping) and honor `mat.alpha`.
> - **GPU exclusivity (HPC).** On `Exclusive_Process` GPUs (e.g. iREMB P100/V100), a Python process that
>   already holds a Claude-SD CUDA context cannot also launch the real `mumax3` on the *same* GPU
>   (`cuda.Init`/`CtxCreate` fails, "device busy"). Run Claude-SD and mumax3 on **separate GPUs / jobs**.

```python
# Fast energy relaxation (dynamics not needed) — RelaxGPU
relax = mm.RelaxGPU(g)
opts  = mm.RelaxGPUOptions(); opts.threshold = 1e-4*mat.Ms; opts.max_steps = 40000
relax.upload(m0); relax.run(mat, demag, fields, opts); relax.download(m0)

# Physically faithful relaxation at a chosen damping — integrate the real LLG for a fixed time
mat.alpha = 0.05
integ = mm.RK45IntegratorGPU(g)
integ.upload(m0)
t = 0.0
while t < 30e-9:                 # 30 ns of real LLG dynamics
    t += integ.step(mat, demag, fields)   # step() returns the dt it took
integ.download(m0)

# field sweep (e.g. SP#3 hysteresis or SP#2 remanence) — see benchmarks/sp2/
res = mm.gpu_hysteresis_loop(rk4, mat, demag, fields, zeeman, H_list, m_cpu)
```

> **Convergence tip:** for *non-uniform* equilibria use a torque-based stop (`RelaxGPU`/`MinimizeGPU`) —
> a neighbour-angle criterion never converges for flux-closure/vortex states. But when the *equilibrium
> selected* matters (skyrmion vs uniform vs stripe near $D_c$), the operator itself is a physics choice:
> a seeded `MinimizeGPU` reports **metastability** (does the seed survive?), while a real-LLG `RK45` run
> and mumax3's `Minimize()`/damped `Run()` report the **relaxed/ground-state** boundary.

**Case study — matching the operator.** The Claude-SD showcase maps the same DMI–PMA skyrmion phase
diagram (8 × 8 values of D and K, 192 × 192 × 3 nm film, mumax3 `NeelSkyrmion(1,-1)` seed in both codes)
three ways against mumax3 (v1.3.1 recheck, `benchmarks/recheck_v131/phase/`). Full LLG dynamics in both codes
(`RK45IntegratorGPU` vs `Run(30ns)`, same `α = 0.05`) agree in classification at **64 of 64** cells (|ΔQ| < 0.05
at 63). Barzilai–Borwein minimization (`MinimizeBBGPU` vs `Minimize()`) agrees at **62 of 64** (float64) and
61 (float32), and the precession-free `RelaxGPU` vs `Minimize()` at **61 of 64**; every disagreement lies in
the multi-domain region above $D_c(K_\mathrm{eff})$ or in the $K_\mathrm{eff}<0$ row, where the outcome depends
on the path. The lesson: report the integrator **and** its damping; a cross-code comparison is only meaningful
when the operator, damping, and demag setting all match (see §4.8).

### 4.5 Precision & FFT backend

See [§2.5 Choosing a build](#25-choosing-a-build-cpu--gpu--precision--fft-backend) for the full preset
matrix, selection guidance, and how to point Python at a given build. In short: `f32` is 4–6× faster than
`f64` on Blackwell but plateaus at ~1e-6 relative error — validate topology-sensitive observables (skyrmion
charge *Q*) against an `f64` run; pick **cuFFT** for small / power-of-two grids and **VkFFT** for large 3-D
or non-power-of-two sizes.

### 4.6 Running mumax3-syntax `.mx3` scripts (on the Claude-SD engine)

`micromag.mx3` is an **interpreter**: it parses a `.mx3` file written in the mumax3 scripting *language* and
executes it **entirely on the Claude-SD (micromag) engine** — GPU if available, else CPU. **It does not call
the mumax3 program** and mumax3 does not need to be installed; only the input syntax is mumax3-compatible, the
computation is 100 % Claude-SD. Only a subset of the language is supported; a statement outside it stops the
script with the line number (`--lenient` skips it with a warning instead). This is distinct from the benchmark scripts under `benchmarks/` and notebooks 41–50,
which *do* invoke the real mumax3 executable for cross-validation.

Ready-made scripts live in [`examples/mx3/`](../examples/mx3/) (`sp4`, `disk`, `regions`, `relax_demo`,
`loop_test`, `bext_ac`); see `examples/mx3/README.md` for the supported commands.

```python
import micromag as mm
eng = mm.run_mx3("examples/mx3/sp4.mx3", outdir="out")   # CPU or GPU (auto-selected)
print(mm.mean_magnetization(eng.m))                       # final <m>
```

Or from the command line: `python -m micromag.mx3 examples/mx3/sp4.mx3 [out_dir]`. Supported subset:
grid/cell, `Msat`/`Aex`/`alpha`/`Ku1`/`Dind`, `m` init, regions, time-dependent `B_ext`,
`relax`/`minimize`/`run`/`steps`, `save`/`tableSave`, and Go-style `for`/`if`. `minimize()` is the
Barzilai–Borwein minimiser (`MinimizeBBGPU` on the GPU backend with open boundaries, CPU `minimize_bb()` on
the CPU backend) and honours `MinimizerStop`, `MinimizerSamples` and `MinimizeWallClockTime`;
`MinimizeMethod = "descent"` selects the pre-1.3.0 `MinimizeGPU` path. On the GPU backend with PBC,
`minimize()` keeps the previous high-damping stepping fallback (as `relax()`). A ready-to-run script is
[`examples/run_mx3_example.py`](../examples/run_mx3_example.py) (auto-selects GPU/CPU). For the complete
list of supported and **unsupported** mumax3 API, see
[Appendix A — mumax3 `.mx3` API coverage](#appendix-a--mumax3-mx3-api-coverage).

### 4.7 Benchmarking your own setup

The `benchmarks/` suite is reproducible: `run_throughput_cs.py`, `run_throughput_mumax.py`,
`run_throughput_mumaxplus.py` → `make_report.py`. Timing is hardened (size-tiered step counts,
5-repeat median + IQR). See `benchmarks/RESULTS_2026.md` for the methodology and full results.

### 4.8 mumax3 conventions & cross-code interoperability

Claude-SD is deliberately aligned to mumax3's sign and seed conventions so that a `.mx3` script or a
side-by-side benchmark reproduces the same physics. The points below are the ones that most often trip
up a cross-code comparison. **If two codes disagree, check these before suspecting the effective field.**

**Topological charge $Q$ — compare magnitudes, not raw signs.** The sign of $Q$ depends on the
finite-difference solid-angle convention (the order of the lattice cross product) *and* on the texture's
chirality/polarity. Claude-SD's `mm.topological_charge_Q()`, mumax3's `ext_topologicalcharge`, and an
ad-hoc NumPy `Σ m·(∂ₓm×∂ᵧm)` proxy can legitimately differ **in sign** for the *same* state. Classify
phases by **`|Q|`**, and when you do need to compare signs, compute both sides with the *same* definition
on the *same* array. (In the showcase phase diagrams the Claude-SD panel uses `topological_charge_Q` and
the mumax3 panel a NumPy proxy, which is why isolated cells show opposite signs at equal `|Q|`.)

**Skyrmion polarity & seed.** `NeelSkyrmion(charge, pol)` follows mumax3: **`pol=+1` → core up (+z)**,
`pol=-1` → core down (unified in commit `c09c3da`; 6 seed tests updated). A Néel vs Bloch seed differs in
the in-plane winding; match `charge`, `pol`, and the DMI sign together or the seed may relax out.

**DMI sign & free boundaries.**

- **Interfacial DMI** matches mumax3's `Dind` sign directly.
- **Bulk DMI** now satisfies **`D_CS = D_mumax3`** (`Dbulk`) *and* is variationally consistent
  (field $= -\delta E/\delta m$), fixed in `c16f118`; the `.mx3` runner maps `Dbulk` with **no** sign flip.
- The **Rohart–Thiaville free-boundary condition** is applied by default (commits `97ea1d8`, `34bf3c5`,
  incl. geometry-mask / zero-`Msat` edges) — without it a uniform PMA+DMI film is a spurious equilibrium
  (edge canting 0 instead of the analytic $\sin\theta = D/2\sqrt{AK}$). The legacy naive stencil is
  available via the `open_bc` property on the DMI field classes.

**Zhang–Li STT — the `u` prefactor.** mumax3 folds the $1/(1+\xi^2)$ factor into the adiabatic velocity;
Claude-SD does **not** by default. Set `ZhangLiSTT(.GPU).thiaville_u = True` (the `.mx3` runner does this
automatically) to reproduce mumax3's velocity — otherwise $|v|$ differs by up to ~25 % at $\xi=0.5$
(`7e2ca98`).

**Demag parity.** A cross-check must match the demag setting on *both* sides: mumax3 `EnableDemag=false`
corresponds to Claude-SD `mm.ZeroDemagGPU()`. Mismatched demag was the origin of an early cell-by-cell
residual (~0.15) in a bulk-DMI edge-canting comparison that dropped to **0.0** once demag was matched.

**Per-cell materials.** `set_material_field()` reaches the DMI prefactor on **both** CPU and GPU DMI
classes (`656aba2`, `5c2828a`), so granular per-cell `Ms` is honored identically on either backend;
this matches the existing per-cell exchange/anisotropy/cubic/surface-`Ks` support.

**Recipe for a converging cross-code comparison.** Agreement requires **all** of: (1) the same effective
field (DMI sign, free-BC, demag on/off), (2) the same relaxation *operator class and damping* (see §4.4 —
real-LLG-vs-real-LLG, or minimizer-vs-minimizer, at the same `α`), and (3) the same seed (charge, polarity,
Néel/Bloch). Match all three and Claude-SD and mumax3 agree (the showcase classifies 64 of 64 cells alike under
matched `α=0.05` LLG dynamics, §4.4); break any one and the two can land in different basins near $D_c$.

### 4.9 Non-uniform layer thickness (z)

Multilayer stacks often mix very different thicknesses (e.g. a 3 nm free layer on a 1 nm spacer).
Instead of refining the whole stack to the thinnest layer, give each layer its own thickness:

```python
g = mm.StructuredGrid.layered(64, 64, 4e-9, 4e-9, [3e-9, 1e-9])   # or mm.StructuredGrid(nx, ny, dx, dy, [...])
g.is_uniform_z, g.dz_layers, g.dz_k(0), g.z_lower(1), g.cell_volume_layer(1), g.total_volume
demag = mm.DemagField(g)        # CPU; mm.DemagFieldGPU(g) on GPU — same classes, layered engine inside
exch  = mm.ExchangeField()      # z part in energy-consistent flux form
```

`DemagField`/`DemagFieldGPU` switch to an in-plane 2-D FFT plus a layer-pair sum with the exact
unequal-box Newell tensor (far pairs by quadrature), so every CPU/GPU integrator, `RelaxGPU` and
`MinimizeGPU`/`MinimizeBBGPU` work unchanged. Exchange, Zeeman, uniaxial/cubic anisotropy, interfacial DMI, RKKY,
magnetoelastic, the thermal field (σ ∝ 1/√t_k; CPU, Heun GPU, Depondt GPU) and the energies are
layer-aware; `mean_magnetization` is thickness-weighted and `write_vtk_legacy` writes the true z
coordinates. Replica batching works too: `mm.BatchedLLGGPU(R, g, cfg, dt)` accepts a layered grid
(z exchange in flux form, thermal σ ∝ 1/√t_k, `enable_demag()` uses a replica-batched layered demag:
in-plane 2-D cuFFT with batch 3·nz·R and the same layer-pair kernel; `get_avg_m()` is
thickness-weighted). R = 1 reproduces `DepondtMertensGPU` on the same layered grid to ~1e-15, and the
batched layered demag equals `DemagFieldGPU` per replica bitwise (§8.10).

```python
g = mm.StructuredGrid.layered(4, 4, 3e-9, 3e-9, [1e-9, 2e-9])    # e.g. a 1+2 nm free layer
b = mm.BatchedLLGGPU(128, g, cfg, dt=5e-15, seed=1)
b.enable_demag()                       # layered batched demag (force_layered=True: same engine on a uniform grid)
b.set_J([J]*128); b.set_T([300.0]*128); b.set_uniform(0, 0, 1); b.run(40000)
```

Bulk DMI, Zhang–Li, surface anisotropy, periodic demag, MFM and `save_ovf` reject a layered grid
with `ValueError`; `grid.dz` / `grid.cell_volume` raise on a layered grid (use `dz_k(k)` /
`cell_volume_layer(k)`). Equal thicknesses give the ordinary uniform grid.
Formulae, algorithm and the measured verification table: `docs/design/layered_z_demag.md`.

---

## 5. Using & extending Claude-SD with Claude Code

Claude-SD was **built and optimized with [Claude Code](https://claude.com/claude-code)** — and we recommend
*using* it with Claude Code too. The repo ships a `CLAUDE.md` playbook (architecture, SI conventions,
build/test commands, the full API surface) that an agent reads first, so it stays consistent with the
codebase from the start. Typical things to ask:

- **Run & script simulations** — *"relax a 256 nm Permalloy disk and plot the vortex core"*, or *"sweep DMI
  from 2–5 mJ/m² and report the skyrmion charge Q"*: it writes the Python (correct build, fields, integrator),
  runs it, and shows the result.
- **Pick the right build & integrator** — it knows the preset matrix (§2.5) and `recommend_integrator()`.
- **Explain & debug** — *"how does the periodic demag kernel work?"*, or diagnose a run that won't converge.
- **Analyze results** — compute the topological charge, domain-wall width, FMR spectrum, or plot a sweep.
- **Extend the engine** — add a field / standard problem / kernel with a CPU reference and a test (§5.1–5.4).

You don't need Claude Code to use Claude-SD, but it is the fastest path from a physics question to a running,
validated simulation. (The sibling project *MuMax-CO* is a published case study of optimizing mumax3 with
Claude Code.)

### 5.1 Why the repo is "agent-friendly"

- **`CLAUDE.md`** at the root is the agent's playbook: build commands, the layer model
  (`types → grid → field → material → effective_field → integrator`), every field/integrator class, SI
  conventions, and the test-tag map. An agent reads this first and stays consistent with the codebase.
- **Tight test harness:** 232 CPU + 113 GPU Catch2 tests, tagged (`[demag]`, `[llg]`, `[gpu]`, …). New
  code is expected to come with a test; the agent runs `ctest` / `unit_tests_gpu.exe "[tag]"` to verify.
- **Mirrored CPU/GPU design:** every GPU field implements the same `IEffectiveField` interface as its CPU
  twin, so adding a feature has a clear template to copy.

### 5.2 A good extension workflow

1. **Describe the goal precisely** — e.g. *"Add a cubic-plus-uniaxial combined anisotropy GPU field, with a
   CPU reference and a `[anisotropy][gpu]` test comparing the two."*
2. Let Claude Code **read `CLAUDE.md` + the nearest existing field** (e.g. `field_kernels_gpu.cu`) and
   implement the new kernel, the host class, the pybind11 binding, and the test.
3. **Build & test:** `cmake --build build/windows-msvc-cuda --config Release` then run the new test tag.
4. **Validate physics** against a known limit or the CPU path (GPU-vs-CPU agreement to ~1e-6, and
   µMAG/analytic checks).

### 5.3 High-value things users commonly add this way

- **A new effective-field term** (custom anisotropy, biquadratic exchange, dipolar tweak): copy an
  existing `*_gpu.cu` kernel + `IEffectiveField` class + binding + a GPU-vs-CPU test.
- **A new standard problem or validation app** (SP#2 was added exactly this way: `benchmarks/sp2/`).
- **A new integrator or a kernel optimization** (the fused local-field kernel and CUDA-Graph capture were
  added/iterated with the agent; *MuMax-CO* shows a 2–5× CUDA-Graph speedup achieved this way).
- **A Python convenience/analysis helper** in `python/micromag/__init__.py` (a new init state, topological
  diagnostic, or plotting routine) — these need no rebuild.
- **More benchmarks**: drop a scenario into the `benchmarks/` harness; it writes the unified
  `all_solvers.json` and `make_report.py` renders the tables/figures.

### 5.4 Guardrails to ask the agent to honor

- Keep **SI conventions** (`H` in A/m, `H_demag = -N·M`, `γ₀ = 1.76085963e11`) — documented in `CLAUDE.md`.
- Add code behind the existing **interfaces** (`IEffectiveField`, `ISpinTorque`, `IDemagGPU`) so it composes.
- **Always add a test** and run the relevant tag; for GPU code, verify against the CPU path and confirm all
  four CUDA builds still pass.
- Respond in small steps for large changes (don't regenerate whole files unnecessarily).

---
---

# Part B — Reference

## 6. Physical model

### 6.1 Landau–Lifshitz–Gilbert equation

The magnetization dynamics obey the LLG equation in Landau–Lifshitz form:

```
dm/dt = -γ' µ₀ (m × H_eff) - γ' α µ₀ m × (m × H_eff)
```

where:
- **m** = M/Ms is the unit magnetization vector
- **H_eff** [A/m] is the effective field (sum of all contributions)
- **γ₀** = 1.7609×10¹¹ rad T⁻¹ s⁻¹ is the gyromagnetic ratio
- **γ'** = γ₀ / (1 + α²) is the reduced gyromagnetic ratio
- **α** is the dimensionless Gilbert damping parameter
- **μ₀** = 4π×10⁻⁷ T·m/A is the permeability of free space

The two terms are precession (first) and damping toward the effective field (second). Spin-torque terms
(§6.6–6.8) are added as extra `dm/dt` contributions at each integrator stage.

### 6.2 Effective field contributions

```
H_eff = H_exchange + H_demag + H_Zeeman + H_aniso + H_DMI + H_RKKY + H_ME + H_surf [+ H_thermal]
```

Each contribution implements `IEffectiveField` and **adds** to `H_eff` (never zeros it). All have GPU
drop-ins with the same interface, and support per-cell material parameters (§8.7).

#### 6.2.1 Exchange field

```
H_exchange = (2A / μ₀ Ms) ∇²m
```

Discretized as a 6-point Laplacian on the structured grid (x-fastest layout):

```
∇²m ≈ [m(i+1) + m(i-1) + m(j+1) + m(j-1) + m(k+1) + m(k-1) - 6 m(i,j,k)] / dx²
```

Boundary conditions: **Neumann** (∂m/∂n = 0 at surfaces, default) or **Periodic**. At grain boundaries
the per-cell exchange uses the harmonic mean of A. Parameter: exchange stiffness **A** [J/m].

#### 6.2.2 Demagnetization field (open BC)

```
H_demag = -N · M = -N · (Ms m)
```

**N** is the symmetric demag tensor from the Newell (1993) analytical formulas. The convolution is done in
frequency space (FFTW on CPU, cuFFT/VkFFT on GPU):

1. Zero-pad magnetization to 2N in each dimension.
2. Forward FFT → pointwise multiply with the kernel → inverse FFT.
3. Divide by the (padded) transform size (unnormalized FFT convention).

Zero-padding converts the FFT's circular convolution into the required linear (aperiodic) convolution.

**Far-field accuracy (since 2026-12).** The Newell 64-term alternating sum cancels terms of size ~R³
(in cell units) down to a result of size ~V/R³, so in double precision its per-element relative
error grows roughly as R⁶·ε: for 5 nm cubes 8e-7 at 32 cells, 4e-3 at 128, 0.13 at 256 cells, and
far worse for elongated cells (5×5×0.3 nm: 1e-4 at 32 cells, 26× the element at 256 cells). Every
demag kernel (CPU `DemagField`, `DemagFieldGPU`, `BatchedDemagGPU`, both periodic classes, the
layered engines) therefore uses exact Newell only for centre distances ρ < 8 × the largest cell
dimension and Gauss–Legendre quadrature of the point-dipole kernel over the two cells beyond
(`include/micromag/demag_tensor.hpp`; per-element error ≤ 5e-13 there). Measured field change
(max|ΔH|/max|H|, old vs new = the old kernel's error): SP#4 200×50×1 1.8e-9 (uniform m) / 2.4e-8
(random m); 256×256×1 film (4, 4, 1 nm) 8.7e-8 / 1.6e-6; 512×512×1 film 8.4e-7 / 2.3e-5;
64×64×16 block 3.3e-10 / 4.2e-9. SP#4 ⟨mx⟩(1 ns) changes by 7.6e-10 (−0.98204517 → −0.98204518).
To reproduce the legacy kernel (e.g. for regression comparisons):

```python
mm.set_demag_far_field_rho(0.0)       # or env MICROMAG_DEMAG_FAR_FIELD_RHO=0; read at construction
demag_legacy = mm.DemagField(grid)    # pure Newell; demag_legacy.far_field_rho == 0
mm.set_demag_far_field_rho(8.0)       # default
mm.demag_pair_tensor(ix, iy, iz, dx, dy, dz, rho_ff=8.0)   # (xx, yy, zz, xy, xz, yz) of one element
```

Details and the full error tables: `docs/design/layered_z_demag.md` §4.

#### 6.2.3 Demagnetization field (periodic BC)

For full 3D periodicity, the periodic kernel sums standard Newell tensors over ±n_rep image cells:

```
N^periodic(r) = Σ_{n ∈ Z³, |n| ≤ n_rep} N^Newell(r + n·L)
```

(default `n_rep = 2` → 125 images). No zero-padding (FFT size = grid size → 8× smaller FFT than open BC).
The k = 0 mode is set to zero (toroidal convention: uniform m gives no demag field). Image terms are
far pairs, so each uses the same far-field rule as the open-BC kernel (§6.2.2); CPU and GPU share one
image-sum routine (before 2026-12 the GPU class had its own Newell helper with wrong off-diagonal
terms at negative offsets, see the design note §4).

#### 6.2.4 Zeeman field

```
H_Zeeman = H_ext   (applied field, A/m)
```

Uniform (`ZeemanField`) or spatially varying / time-dependent via per-cell fields.

#### 6.2.5 Uniaxial anisotropy

```
H_aniso = (2K₁/μ₀Ms)(m·û)û  [+ (4K₂/μ₀Ms)(m·û)³û]
```

**K₁, K₂** [J/m³] are the anisotropy constants, **û** the easy axis. Cubic, surface, and 2nd-order
anisotropies are also available (`CubicAnisotropyField`, `SurfaceAnisotropyField`).

#### 6.2.6 Dzyaloshinskii–Moriya interaction (DMI)

Interfacial and bulk DMI are provided (`InterfacialDMIFieldGPU`, `BulkDMIFieldGPU`), parameterized by
**D** [J/m²]. Interfacial DMI stabilizes Néel skyrmions for D below the critical
`D_c = 4√(AK)/π`. The GPU kernels are per-cell gather (race-free) and honour single-stream composition.

> **Convention.** The interfacial-DMI sign and the skyrmion-seed polarity follow the mumax3 /
> Rohart–Thiaville convention: `mm.neel_skyrmion(grid, r, charge, pol)` sets **`pol = +1` → core up**,
> **`pol = −1` → core down** (so DMI values and skyrmion chirality are directly comparable with mumax3).

#### 6.2.7 RKKY, magnetoelastic, surface

- **RKKY** interlayer exchange couples spins across a spacer (region-pair coupling).
- **Magnetoelastic** anisotropy from a strain tensor.
- **Surface** (Néel) anisotropy at film interfaces.

### 6.2a Spin torques are Gilbert-form (fixed 2026-11)

All three spin torques below (Slonczewski, SOT, Zhang–Li) are **defined in the Gilbert form** of the LLG
equation, `dm/dt = −γ m×H + α m×dm/dt + T`, as in the literature and in mumax3. The integrators evaluate
the explicit Landau–Lifshitz form, so each torque enters as `(T + α m×T)/(1+α²)` (mumax3
`addslonczewskitorque2` / `addzhanglitorque2`). Consequences:

- For Zhang–Li, **ξ is the physical non-adiabatic β**: ξ = α gives a rigid drift v = u; in the
  precessional regime of an axially symmetric wall v = u(1+αξ)/(1+α²).
- A pure damping-like Gilbert torque acquires a field-like part of relative size α in LL form (and vice versa).
- The conversion uses the uniform `mat.alpha` (batched integrators: `cfg.alpha`); per-cell α from a
  `MaterialField3D` is not used inside the torque.

**Before 2026-11 the torques were added to the LL right-hand side without this conversion** (ξ then acted
as β_eff ≈ α + ξ(1+α²); DL/FL mixing by α was missing). `torque.gilbert_form = False` (and
`cfg.gilbert_form = False` on `BatchedLLGConfig` / `BatchedMacrospinConfig`) restores the old behaviour
for reproducing earlier results only. Regression tests: `tests/test_stt_gilbert_ll.cpp`.

### 6.3 Spin-transfer torque (Slonczewski)

Current-perpendicular-to-plane (CPP) STT:

```
τ_STT = a_J [m × (m × p̂)] + b_J [m × p̂]
a_J = γ₀ ħ J / (2 e Ms d) · ε(m·p̂)   [rad/s]   (damping-like)
ε(m·p̂) = P Λ² / [ (Λ²+1) + (Λ²−1)(m·p̂) ]      (mumax3 angular efficiency)
b_J = −β a_J                                    (field-like)
```

- **p̂** fixed-layer polarization direction; **J** [A/m²] current density (J < 0 switches AP→P);
  **P** ∈ [0,1] spin polarization; **d** [m] free-layer thickness.
- **Λ** Slonczewski angular-asymmetry parameter (mumax3 `Lambda`). **Λ = 1 (default)** gives
  ε = P/2 (mumax3 default); **Λ → ∞** recovers the constant ε = P (legacy form). Pass it as the
  last argument: `mm.SlonczewskiSTT(J, P, d, p, beta=0.0, Lambda=1.0)` (CPU and GPU).
- **Sign** (measured): `sign(a_J) = sign(J)`. Positive J is antidamping and destabilizes m ∥ p̂
  (drives P→AP); negative J stabilizes m ∥ p̂ (AP→P). The T=0 antidamping instability threshold
  is measured from a slightly tilted seed (the exact m ∥ p̂ pole has zero STT torque).

### 6.4 Spin-orbit torque (SOT)

```
τ_SOT = a_SOT [ η_DL m×(m×σ̂) + η_FL (m×σ̂) ]
a_SOT = γ₀ ħ |J_c| |θ_SH| / (2 e Ms d_FM)
```

**θ_SH** spin-Hall angle, **σ̂** = ẑ × Ĵ_c the spin-polarization direction set by the heavy-metal geometry.

### 6.5 Zhang–Li (in-plane current-driven) torque

Adiabatic + non-adiabatic torque from an in-plane spin-polarized current (used for SP#5 vortex-core
gyration): parameters current density **J**, polarization **P**, non-adiabaticity **ξ**.

```
Gilbert form:  T_ZL = u [ (ĵ·∇)m − ξ m×(ĵ·∇)m ],   u = P μ_B |J| / (e Ms)
LL form used:  u/(1+α²) [ −(1+αξ) m×(m×(ĵ·∇)m) − (ξ−α) m×(ĵ·∇)m ]      (see §6.2a)
```

### 6.6 Stochastic LLG (thermal fluctuations)

```
dm/dt = τ_LLG(m, H_eff + H_th)
H_th ~ N(0, σ),  σ = sqrt(2α k_B T / (μ₀ Ms γ₀ V Δt))
```

The Heun (Stratonovich) scheme preserves the correct Boltzmann distribution at equilibrium. Noise scales
with temperature **T**, damping **α**, cell volume **V**, and time step **Δt**. Finite-T runs require a
fixed-step integrator (Heun) — the adaptive RK45 is not valid for the SDE.

---

## 7. Numerical methods

### 7.1 Fixed-step RK4 (CPU and GPU)

Classic 4-stage Runge–Kutta with fixed Δt, followed by per-cell renormalization |m| = 1:

```
k1 = f(m);  k2 = f(m + Δt/2 k1);  k3 = f(m + Δt/2 k2);  k4 = f(m + Δt k3)
m_new = m + (Δt/6)(k1 + 2k2 + 2k3 + k4)
```

Exchange-stability limit:  `Δt_max ≈ 2.83 / (γ₀ × (2A/Ms) × (π/dx)²)`.
For Permalloy at dx = 5 nm: Δt_max ≈ 1.25 ps.

### 7.2 Adaptive DOPRI5 / RK45 (CPU and GPU)

Dormand–Prince embedded RK pair (5th/4th order) with First-Same-As-Last (FSAL):

- 7 evaluations per trial step; 6 effective per accepted step (FSAL).
- Error norm: ‖e‖ = sqrt[(1/3N) Σ (eᵢ/scᵢ)²], scᵢ = atol + rtol·max(|mᵢ|,|m̃ᵢ|).
- Step control: h_new = h × clip(safety × (1/‖e‖)^0.2, fac_min, fac_max).
- GPU: error reduction by a block-parallel kernel; one device-to-host scalar copy per trial step
  (negligible vs the H_eff cost). Default tolerances rtol = 10⁻⁴, atol = 10⁻⁶.

### 7.3 Stratonovich Heun (SLLG)

Predictor–corrector for the Stratonovich SDE, using the **same** noise sample η in both evaluations:

```
Predictor:  m* = normalize(m + Δt f(m, H_eff + η))
Corrector:  m_new = normalize(m + (Δt/2)[f(m, H+η) + f(m*, H_eff(m*)+η)])
```

Noise is generated per step on GPU with cuRAND.

### 7.4 Energy minimizers

- **RelaxGPU** — damped-LLG to a torque threshold (good for flux-closure/vortex equilibria).
- **MinimizeGPU** / CPU `minimize()` — Euler steepest descent with an energy backtracking line search
  (monotone; keeps a seeded topology).
- **MinimizeBBGPU** / CPU `minimize_bb()` — Barzilai–Borwein steepest descent, the mumax3 `Minimize()`
  algorithm (Exl et al., *J. Appl. Phys.* **115**, 17D118 (2014)): Cayley update
  `m = ((4 − h²|k|²) m₀ + 4hk)/(4 + h²|k|²)` along the precession-free torque `k = −m×(m×H)`,
  BB1 `h = Δm·Δm / Δm·Δk` on even steps and BB2 `h = Δm·Δk / Δk·Δk` on odd steps (`Δk = k₀ − k`),
  stop when `max|Δm|` over the last `samples` steps ≤ `stop_max_dm`. See §4.4 for the comparison table.

**Choosing a minimiser.** BB is non-monotone: its early steps can be large, so from a seed far from
equilibrium (a sharp step-profile disk, an analytic ansatz in a region where the seeded texture is
only metastable) it can leave the seed's basin. mumax3 `Minimize()` does the same from the same seed.
Measured (2026-12-08, identical OVF seeds in both codes): the NB26 skyrmion
(D = 3.0 mJ/m², above D_c(K_eff)) goes from Q = −0.97 to +2.01 under `MinimizeBBGPU` and to −2.32
under mumax3 `Minimize()`, while `MinimizeGPU`, `RelaxGPU` and mumax3 `Relax()` keep it (−0.86 to
−0.90); a 20 nm m_z = −1 disk at D/D_c = 0.68 collapses (Q ≈ 0.08) under both BB implementations.
To keep a seeded metastable topology, use `RelaxGPU` (or the monotone `MinimizeGPU`) first, as
mumax3 users do with `Relax()` before `Minimize()`. Use BB for speed near equilibrium and for
mumax3-matched comparisons.

BB stops on a small change of m, not on a small energy gradient at a minimum, so it can also stop on a
saddle point. Measured on a PMA film (K = 0.91 MJ/m³, D = 1.79 mJ/m², 64×64×1, skyrmion seed with 10⁻⁶
random perturbations, 100 runs each): float64 `MinimizeBBGPU` 0/100, float32 4/100 and mumax3 `Minimize()`
1/100 ended in the same in-plane flux-closure saddle (E = +1.5×10⁻¹⁵ J against −7.9×10⁻¹⁷ J for the
uniform ground state) with "converged" reported. The `.mx3` `minimize()` therefore compares the total
energy before and after and warns when it rose (`minimize_energy_rose`); with the Python API, compare
`E` before and after the call yourself, or use float64 for such films.

### 7.5 Exchange-stability time-step guideline

| dx (nm) | l_ex / dx | Δt_max (ps) | Recommended Δt (fs) |
|---------|----------|------------|---------------------|
| 10 | 0.57 | 5011 | 50 |
| 5  | 1.14 | 1253 | 50 |
| 3  | 1.90 | 451  | 18 |
| 2  | 2.84 | 200  | 8  |

(Permalloy: Ms = 800 kA/m, A = 13 pJ/m)

### 7.6 Choosing an integrator (`recommend_integrator`)

| Situation | Recommended | mumax3 equivalent | Why |
|---|---|---|---|
| Finite temperature (T > 0), no spin torque | **DepondtMertensGPU** | `SetSolver(2)` (Heun; closest) | Stratonovich, norm-exact rotation; fixed step |
| Finite temperature with STT/SOT | **HeunIntegratorGPU** | `SetSolver(2)` | Stratonovich; Depondt–Mertens has no torque path |
| `goal="relax"` | **RelaxGPU** | `Relax()` | damping-only, step ≤ ½ Euler limit, torque threshold |
| `goal="minimize"` | **MinimizeBBGPU** | `Minimize()` | same algorithm: Barzilai–Borwein steepest descent, stop on max\|Δm\|; relax first if far from equilibrium |
| T = 0 dynamics, α ≥ 0.3 | **Heun** | `SetSolver(2)` | precession quenched; 2 evals/step |
| T = 0 dynamics, 0.05 ≤ α < 0.3 | **Heun** if phase error < 1°, else **RK4** | `SetSolver(2)` / `SetSolver(4)` | analytic phase-error estimate |
| T = 0 dynamics, α < 0.05 | **RK45-DP** | `SetSolver(5)` | adaptive step → fewest evaluations |

`recommend_integrator(mat, T_K, goal, dt, spin_torque=False)` returns a dict with the choice, a reason,
the phase-error estimate, a usage snippet, and `mumax3` / `mumax_solver` (the matching mumax3 call and
`SetSolver` index) so cross-solver runs use equivalent schemes. For replica ensembles use the batched
engines (§8.10).

---

## 8. Python API reference

All examples use the modern module name: `import micromag as mm` (CPU and GPU builds both export
`micromag`). Symbols below exist on both unless marked GPU.

### 8.1 Grid and field

```python
grid = mm.StructuredGrid(nx, ny, nz, dx, dy, dz)   # dx,dy,dz in meters
grid.nx, grid.ny, grid.nz       # cell counts
grid.dx, grid.dy, grid.dz       # cell sizes [m]
grid.size                        # total cell count

m = mm.VectorField3D(grid)
m.set_uniform(mm.Vec3(mx, my, mz))
m.set_vortex(cx, cy, core_radius)    # in-plane vortex
m.normalize()                         # enforce |m| = 1 per cell

arr = mm.to_numpy(m)             # (nz, ny, nx, 3) float array
mm.from_numpy(m, arr)            # copy a numpy array into the field
mx, my, mz = mm.mean_magnetization(m)
mm.write_vtk_legacy("m.vtk", m, "m")
```

### 8.2 Material

```python
mat = mm.Material.permalloy()   # Ms=800 kA/m, A=13 pJ/m, K=0, α=0.02
mat = mm.Material.cobalt()      # Ms=1400 kA/m, A=30 pJ/m, K=450 kJ/m³, α=0.05
mat = mm.Material.iron()        # Ms=1700 kA/m, A=21 pJ/m, K=48 kJ/m³, α=0.02

mat.Ms          # saturation magnetization [A/m]
mat.A_exchange  # exchange stiffness [J/m]
mat.K_uniaxial  # uniaxial anisotropy constant [J/m³]
mat.easy_axis   # easy-axis unit vector (Vec3)
mat.alpha       # Gilbert damping
```

### 8.3 Effective fields (CPU)

```python
zeeman = mm.ZeemanField(mm.Vec3(Hx, Hy, Hz))            # H in A/m; .H_ext updatable
exch   = mm.ExchangeField()                             # Neumann BC (default)
exch   = mm.ExchangeField(mm.BoundaryCondition.Periodic)
demag  = mm.DemagField(grid)                            # open BC (FFTW; slow ctor)
demag_p= mm.DemagFieldPeriodic(grid, n_rep=2)           # periodic BC
aniso  = mm.UniaxialAnisotropyField()                   # uses mat.K_uniaxial / easy_axis
dmi    = mm.InterfacialDMIField(grid, 3e-3)             # D [J/m²]

heff = mm.EffectiveFieldSum()
heff.add(exch); heff.add(demag); heff.add(zeeman)
heff.total_energy(m, mat)        # total energy [J]
```

> **`DemagFieldPeriodic` is periodic along all three axes** (image sum over ±`n_rep` in x, y and z,
> k = 0 mode zeroed). One-axis periodicity such as mumax3 `SetPBC(10, 0, 0)` (a track periodic in x,
> open in y and z) is **not supported**; on a thin film the periodic kernel also removes the
> thickness-direction shape anisotropy (N_z). For such geometries use the open-BC `DemagField` on a
> long sample, or mumax3.

### 8.4 GPU field drop-ins

```python
demag  = mm.DemagFieldGPU(grid)                  # cuFFT / VkFFT (build-selected)
exch   = mm.ExchangeFieldGPU(grid)               # CUDA Laplacian
zeeman = mm.ZeemanFieldGPU(grid, mm.Vec3(Hx,Hy,Hz))
aniso  = mm.UniaxialAnisotropyFieldGPU(grid)
dmi    = mm.InterfacialDMIFieldGPU(grid, 3e-3)
cubic  = mm.CubicAnisotropyFieldGPU(grid, Kc1, Kc2)

fields = mm.FieldSumGPU()                          # compose for the integrators
fields.add(exch); fields.add(dmi); fields.add(aniso)
```

### 8.5 Integrators (CPU)

```python
integ = mm.RK4Integrator(dt=1e-13)
integ.step(m, mat, heff)                 # advance by dt
integ.step(m, mat, heff, stt_sum)        # with spin torque

opts = mm.RK45Options(); opts.rtol = 1e-4; opts.atol = 1e-6
opts.dt_init = 5e-14; opts.dt_max = 1e-11
integ = mm.RK45Integrator(opts)
dt = integ.step(m, mat, heff)            # returns the dt actually taken

thermal = mm.ThermalField(grid, T_K=300.0, dt=1e-13, seed=42)
integ = mm.HeunIntegrator(dt=1e-13)
integ.step(m, mat, heff, thermal)
```

### 8.6 GPU integrators

```python
# Fixed-step RK4 — zero PCIe per step
integ = mm.RK4IntegratorGPU(grid, dt=5e-14)
integ.upload(m)
for _ in range(N):
    integ.step(mat, demag, fields)
integ.download(m)

# Adaptive DOPRI5
opts = mm.RK45GPUOptions(); opts.rtol = 1e-4; opts.dt_init = 5e-14
integ = mm.RK45IntegratorGPU(grid, opts)
integ.upload(m)
t = 0.0
while t < t_end:
    t += integ.step(mat, demag, fields)
print(integ.n_accepted, integ.n_rejected)

# GPU SLLG (Stratonovich Heun + cuRAND)
integ = mm.HeunIntegratorGPU(grid, dt=1e-13, seed=42)
integ.upload(m); integ.step(mat, demag, fields, T_K=300.0)

# Quasistatic
relax = mm.RelaxGPU(grid)        # damped-LLG to torque threshold
mini  = mm.MinimizeGPU(grid)     # steepest descent + energy line search
bb    = mm.MinimizeBBGPU(grid)   # Barzilai–Borwein (mumax3 Minimize()); CPU: mm.minimize_bb(m, mat, heff)
```

### 8.7 Per-cell materials, geometry, regions

```python
matf = mm.MaterialField3D(grid, mat)       # per-cell Ms/A/K/α/axis
exch.set_material_field(matf)               # GPU & CPU
ani.set_material_field(matf)

mask = mm.circle(grid, ...)                 # ellipse/rect/sphere/layer also available
exch.set_mask(mask)                          # 1 = magnet, 0 = vacuum

rm = mm.RegionMap(grid, 0)
exch.set_region_map(rm)
exch.set_inter_exchange(0, 1, A_IEC=5e-12)

grains = mm.voronoi_grains(grid, n_grains=64, seed=0)   # also poisson_disk_grains
```

### 8.8 Spin torques

```python
stt = mm.SlonczewskiSTT(J=-3e12, P=0.5, d=4e-9, p=mm.Vec3(1,0,0))  # J<0: AP→P
sot = mm.SpinOrbitTorque(J_c=1e12, theta_SH=0.12, d_fm=3e-9, sigma=mm.Vec3(0,1,0))
zl  = mm.ZhangLiTorque(J=1e12, P=1.0, xi=0.05)

stt_sum = mm.SpinTorqueSum(); stt_sum.add(stt)        # CPU
torques = mm.SpinTorqueSumGPU(); torques.add(            # GPU
    mm.SpinOrbitTorqueGPU(grid, 3e12, 0.35, 3e-9, mm.Vec3(0,1,0)))
```

### 8.9 Utilities

```python
arr = mm.batch_to_numpy(frames)                 # (n_frames, nz, ny, nx, 3)
mm.save_animation(frames, "out.gif", component="z", fps=10)
lam, x0 = mm.bloch_dw_width(m, axis=0, comp=2)  # Lilley DW width λ = π/max|dm/dx|
res = mm.skyrmion_phase_diagram_gpu(D_vals, K_vals, grid, mat)
results = mm.parameter_sweep(fn, {"D": D_vals, "K": K_vals}, n_jobs=4)
import micromag.mx3 as mx3; mx3.run("script.mx3")   # mumax3 .mx3 subset
```

### 8.10 Replica batching (finite-T ensembles)

Single-cell macrospin and small (10²–10³ cell) MTJ ensembles leave the GPU
mostly idle when each trial is a separate Python loop (launch/overhead bound,
~26 % utilisation). The **batched engines** add a leading *replica* dimension
`R` and advance all replicas in one kernel launch per step (zero PCIe), giving
50–160× throughput. Each replica carries its **own** current density `J` and
temperature `T` (the sweep axes) — and optionally its own Ms, K1, α, easy axis
and STT thickness (device variation, see below) — integrated with
Depondt–Mertens (|m|=1 exact)
and per-replica Philox noise (statistically independent, bitwise reproducible).
`R=1` reproduces the `DepondtMertensGPU` path to round-off.

```python
# --- single-cell macrospin (Néel–Brown / MTJ switching statistics) ---
cfg = mm.BatchedMacrospinConfig()
cfg.Ms, cfg.alpha, cfg.V, cfg.K1 = 580e3, 0.02, 1e-24, 0.5e6
cfg.easy = mm.Vec3(0,0,1); cfg.p = mm.Vec3(0,0,1)
cfg.d_free, cfg.P, cfg.Lambda = 10e-9, 0.5, 1.0   # Slonczewski ε(Λ)
R = 5000
b = mm.BatchedMacrospinGPU(R, cfg, dt=1e-13, seed=2024)
b.set_J(J_per_replica)      # length R  [A/m²]
b.set_T(T_per_replica)      # length R  [K]
b.run(20000)                # advance all R by 20000 steps
mz = b.get_mz()             # length R   (P_sw = mean(mz < -0.5))

# --- multi-cell grid: exchange + uniaxial + Zeeman + STT + thermal ---
cfg = mm.BatchedLLGConfig()
cfg.Ms, cfg.alpha, cfg.A, cfg.K1 = 800e3, 0.1, 1.3e-11, 0.0
b = mm.BatchedLLGGPU(R, grid, cfg, dt=2e-14, seed=42)
b.enable_demag()            # Phase 2.2: cuFFT batch=3R, shared Newell kernel
                            # (layered grid → layered batched demag; see §4.9)
b.set_uniform(0.1, 0.0, 0.995)
b.set_T([300.0]*R); b.run(2000)
avg = b.get_avg_m()         # per-replica spatial mean, flat [R*3]

# --- retire / refill: variable-length trials (switch-time distributions) ---
b = mm.BatchedMacrospinGPU(R, cfg_m, dt=1e-13, seed=7)
b.set_J([1.05*Jc0]*R); b.set_T([300.0]*R)
b.enable_retire(mz_switch=-0.5)      # freeze a replica when m_z < −0.5
times = []
while len(times) < N_target:
    b.run(2000)
    retired = [i for i,a in enumerate(b.get_active()) if a == 0]
    if retired:
        sc = b.get_stepcount()
        times += [sc[i] for i in retired]     # switch step (× dt = switch time)
        b.refill(retired)                      # fresh Philox stream, back to +easy
```

#### Per-replica material parameters (device-to-device variation, F2)

Besides `J` and `T`, both engines accept per-replica material values, so one
batched run can mix thermal fluctuation and device spread (each replica a
different device). The `cfg` value is the default of every replica; an
all-equal array reproduces the `cfg` run **bitwise** (same seed).

| Setter (length `R`) | `BatchedMacrospinGPU` | `BatchedLLGGPU` | Enters |
|---|---|---|---|
| `set_Ms` | ✓ | ✓ | H_ani = 2K1/(μ0Ms), a_J ∝ 1/(Ms·d), thermal σ; grid: also exchange 2A/(μ0Ms) and the demag source M = Ms_r·m |
| `set_K1` | ✓ | ✓ | uniaxial anisotropy |
| `set_alpha` | ✓ | ✓ | precession prefactor, STT Gilbert→LL map, thermal σ |
| `set_easy_axis` (`(R,3)` or flat `R*3`) | ✓ | ✓ | easy-axis tilt (normalised per replica; the state is not touched) |
| `set_d_free` | ✓ | ✓ | STT prefactor **only** |
| `set_V` | ✓ | — | macrospin thermal volume (σ ∝ 1/√V) |

```python
R = len(J_list) * n_trials
b = mm.BatchedMacrospinGPU(R, cfg, dt=1e-13, seed=7)
b.set_K1(cfg.K1 * (1 + 0.05 * rng.standard_normal(R)))   # σ_K/K = 5 %
b.set_J(np.repeat(J_list, n_trials)); b.set_T([300.0] * R)
b.run(n_steps)
# read back: b.Ms_r, b.K1_r, b.alpha_r, b.easy_r, b.d_free_r (, b.V_r)
```

What is and is not per replica:

* **Macrospin thickness**: a free-layer thickness spread changes both the STT
  prefactor and the thermal volume — set **both** `set_d_free(d_r)` and
  `set_V(area * d_r)`. (Δ = K·V/k_BT varies through `set_K1` and/or `set_V`.)
  The macrospin has no demag, so no shape-anisotropy change follows from Ms or d.
* **Grid engine geometry is shared**: cell size, layer thicknesses, the Newell
  demag kernel, the thermal cell volume and the exchange stiffness `A` are the
  same for all replicas. `set_d_free` there changes the STT prefactor only, not
  the grid thickness. Per-replica cell size/thickness is not supported (it would
  need one demag kernel per replica, i.e. no shared-kernel batching).
* **Per-replica Ms with demag**: the shared kernel is linear in M, so
  `H_r = −N·(Ms_r m_r)` is exact. With all-equal Ms the scalar demag path is
  used (bitwise the pre-F2 result); with distinct Ms an Ms_r-scaled copy of m is
  formed first (one extra `R·3N` buffer, allocated on first use).
* Shared across replicas: `H_ext`, `P`, `Lambda`, `beta`, `p`, `A`.
* **Equivalence with single runs**: replica `r` of a heterogeneous batch equals
  a separate `R=1` run whose `cfg` holds that replica's values and whose Philox
  subsequence is shifted with `set_rng_offset(r)` (macrospin) or
  `set_rng_offset(r*N)` (grid), same seed, T > 0. Measured
  (`tests/test_replica_params_gpu.cpp`): bitwise in the double build, with and
  without demag (uniform and layered grids); in the float32 build bitwise except
  the uniform-grid demag with distinct Ms (~4e-7, the Ms_r·m source is rounded to
  float once). For the macrospin this holds
  until the first `refill()` (refilled replicas use subsequence
  `r + offset + rngid·R`, which depends on `R`).

Demo: `benchmarks/replica_params/run_demo.py` (P_sw(J) with σ_K/K = 5 % vs
thermal only, macrospin and 16×16 MTJ).

Notebook `notebooks/30_thermal_stt_batched_gpu.py` reproduces the notebook-30
Néel–Brown P_sw(J)/P_sw(T) sweeps this way (Part B: 5000 replicas × 20000 steps
in ~0.6 s vs ~2.5 h for the per-trial loop). VRAM scales with `R` — on an 8 GB
card, R≈1024 fits comfortably for ~10³-cell grids; larger grids cap `R`.

#### Rare-event write-error rate: replica branching (F1, macrospin)

Write-error rates of 10⁻⁶–10⁻⁹ cannot be reached by counting failures. The
macrospin engine therefore exposes branching primitives, and
`micromag.rare_event` uses them to run splitting estimators inside one GPU run:

| Engine call (`BatchedMacrospinGPU`) | Meaning |
|---|---|
| `set_weights(w)`, `get_weights()` | per-slot statistical weight (default 1) |
| `resample(src, w)` | one device gather: slot `r` takes the **full** state of old slot `src[r]` (m, J, T, F2 parameters, active flag, step counter) and weight `w[r]`; `src[r] = -1` empties the slot (inactive, reason 3, weight 0) |
| `get_rng_ids()` | per-slot Philox stream id (audit hook) |

RNG rule: slot `r` draws from Philox subsequence `r + rng_offset + rngid[r]·R`.
A slot that keeps its own trajectory (`src[r] == r`) keeps its stream, every
other slot gets `rngid[r] += 1`. Stream ids only increase and different slots
map to disjoint subsequences, so no (subsequence, counter) pair is ever drawn
twice: each clone gets fresh, independent noise
(`tests/test_rare_event_gpu.cpp` checks this, plus bitwise identity of the
continuing trajectory and same-seed reproducibility).

Drivers (pure numpy, decisions depend only on the present ensemble and a
seeded generator → bitwise reproducible):

```python
from micromag import rare_event as rev
G, Rg = 256, 256                                   # 256 independent ensembles x 256 slots
b = mm.BatchedMacrospinGPU(G * Rg, cfg, 1e-13, seed=1)
b.set_J([2.0 * Jc0] * (G * Rg)); b.set_T([300.0] * (G * Rg))
t = np.arange(0.5, 2.26, 0.125) * 1e-9             # multiples of tau
res = rev.weighted_ensemble(b, G, t, dt=1e-13, tau=25e-12, x_thr=-0.5, seed=1)
res.mean(), res.ci(0.95)                           # WER(t) and Student-t CI over the G groups
res.weight_sum, res.occupancy, res.replica_steps   # audits and cost
```

* `rev.weighted_ensemble` — weighted ensemble (Huber & Kim 1996): every `tau`
  the slots of each group are binned in `s = 1 − m_z` (`rev.default_edges()`:
  log-spaced near `m_z = 1`), every occupied bin gets an equal share of the
  group's slots and is resampled systematically with child weight
  `W_bin/n_bin`. Unbiased for any bins, group weight conserved exactly, **all
  slots stay active**; one run gives the whole WER(t) curve.
* `rev.fixed_threshold_splitting` — the fixed-threshold time-interval splitting
  of Roy et al., IEEE TMAG 52, 3402106 (2016), in fixed slots: trajectories
  with `m_z > mz_split` are split in two (half weight) when a slot is free,
  trajectories with `m_z <= mz_kill` are discontinued and counted switched.
  Use `mz_kill <= x_thr` (with `mz_kill = 0`, `x_thr = −0.5` the estimate is
  6–22 % low (measured against 2²⁰-trial direct MC) because trajectories in transit are already counted switched).
* `rev.direct` — plain batched MC with the same output format.

The `G` groups never exchange replicas, so they are i.i.d. replicates and the
CI is the Student-t interval of the group means. Different J per group is
allowed (set J per slot before the call). Validation against direct MC and the
Fokker–Planck solution down to ~10⁻¹⁰: `benchmarks/wer_splitting/README.md`.
Scope: macrospin only (`BatchedLLGGPU` has no per-replica RNG stream ids yet).

### 8.11 GPU backend portability (AMD / Intel)

The GPU layer sits on a thin compile-time seam (`gpu_backend.hpp` / `gpu_fft.hpp`
/ `gpu_rng.hpp`) selected by `-DMICROMAG_GPU_BACKEND={cuda|hip|sycl}`, and the
kernels use no vendor-specific intrinsics (no warp-shuffle/ballot, no texture
memory), so porting is mechanical. **CUDA** is the fully built/tested backend. A
**HIP** arm (AMD ROCm) ships in the headers; its runtime, launch, and RNG paths
are validated today via HIP-over-CUDA (`hipcc`, `HIP_PLATFORM=nvidia`; see
`tests/hip_seam_check.cpp`), with native AMD (rocFFT/rocRAND) bring-up in
progress. An **Intel** path via SYCL (AdaptiveCpp/DPC++, which also runs on CPU
and NVIDIA) is planned. Native AMD/Intel builds are available through
collaboration — open an issue or contact <cyyou@dgist.ac.kr>.

---

## 9. µMAG validation

Claude-SD reproduces the µMAG standard problems and is cross-checked against mumax3, mumax+, MuMax-CO, and
an OOMMF double-precision anchor. Full cross-solver numbers: `benchmarks/RESULTS_2026.md`.

### 9.1 Standard Problem #4 (dynamic switching)

**Geometry**: 500×125×3 nm Permalloy (200×50×1 cells, 2.5 nm). **Protocol**: saturate +x, apply Field A
μ₀H = (−24.6, 4.3, 0) mT at t = 0. **Observable**: ⟨mx⟩(t), t_switch.

| Mesh | Solver | ⟨mx⟩(1 ns) | t_switch |
|------|--------|-----------|---------|
| 200×50 (2.5 nm) | Claude-SD f64 RK45 | −0.9839 | 138.4 ps |
| 200×50 (2.5 nm) | mumax+ / mumax3 (f32 RK45) | −0.9845 / −0.9847 | 138.5 / 138.6 ps |
| 250×64 (2 nm) | Claude-SD f64/f32, RK45 or RK4 | −0.9840 | 138.3–138.4 ps |
| 250×64 (2 nm) | mumax3, MuMax-CO / OOMMF (f64 RKF54) | −0.9845 / −0.9849 | 139.0 / 138.8 ps |
| µMAG submissions | 6 series at 2.5 nm / all 11 reaching 1 ns | −0.9819 to −0.9852 / −0.9812 to −0.9863 | 137.2–139.9 ps |

µMAG publishes no single reference value; the submission values are extracted by
`benchmarks/sp4_200x50/fetch_mumag_sp4.py` (→ `mumag_sp4_field1_submissions.json`).
Protocol: relax from m ∝ (1, 0.1, 0) in zero field to the S-state, then apply field A
(data: `benchmarks/sp4_200x50/sp4_crosscode.json`).

### 9.2 Standard Problem #1 (vortex/single-domain crossover)

**Geometry**: square Permalloy L×L×10 nm (5 nm cells, α = 0.5). **Observable**: critical length L_c.

| Quantity | Claude-SD | Literature |
|---|---|---|
| L_c (t = 10 nm) | ≈ 100–115 nm (cell-size dependent; = mumax+ at matched cells) | 110–120 nm |
| Vortex ground state (500 nm) | ✓ | ✓ |
| S-state ground state (200 nm) | ✓ | ✓ |

### 9.3 Standard Problem #2 (remanence & coercivity, new)

**Geometry**: prism L:d:t = 5:1:0.1, field along [1,1,1]. **Observable**: remanent ⟨mx⟩/Ms vs d/ℓ_ex.

| d/ℓ_ex | 2 | 5 | 10 | 20 |
|---|---|---|---|---|
| Claude-SD | 0.994 | 1.000 | 0.998 | 0.970 |
| mumax3 | 1.000 | 1.000 | 0.999 | 0.970 |

Claude-SD tracks mumax3 to ≤ 0.006 across the full sweep.

### 9.4 Standard Problem #3 (hysteresis)

**Geometry**: 1 µm × 1 µm × 20 nm Permalloy (100×100×2 cells, 10 nm). **Protocol**: relax per field, sweep.

| Quantity | Claude-SD | mumax3 | µMAG (dynamic) |
|---|---|---|---|
| Switching field H_sw | −13.8 mT | −13.3 mT | −20 mT |

Energy-minimization H_sw (≈ −13 to −14 mT) differs from the dynamic µMAG reference (−20 mT) by protocol,
not implementation; both codes agree within their protocol. Finer (5 nm) cells improve quantitative accuracy.

### 9.5 Standard Problem #5 (Zhang–Li vortex-core gyration)

**Geometry**: 100×100×10 nm Permalloy, relaxed vortex + in-plane current. **Observable**: core trajectory.
Claude-SD reproduces the vortex-core gyration; core displacement at 8 ns ≈ (−3.5, −14.5) nm.

### 9.6 Slonczewski STT switching

**Geometry**: 160×80×4 nm Permalloy (40×20×1 cells). **Protocol**: J < 0 (AP→P), P = 0.5, d = 4 nm, α = 0.01.

| Quantity | Value |
|---|---|
| Critical current |J_c| | ≈ 0.9×10¹² A/m² |
| Switching time (J = −3×10¹² A/m²) | < 1 ns |
| Final ⟨mx⟩ | +0.997 |

### 9.7 Bloch domain-wall width

`bloch_dw.exe`: measured λ ≈ theory λ = π√(A/K) within 10 % (K = 1e5–4e6 J/m³, dx = 0.5–1 nm).

---

## 10. Performance benchmarks

Measured on NVIDIA RTX 5060 Ti (Blackwell, CUDA 13.2), Windows 11 / MSVC. Full methodology and the
four-solver campaign are in `benchmarks/RESULTS_2026.md`.

### 10.1 CPU vs GPU scaling

Full LLG step (Exchange + Demag + Zeeman, RK4, fixed Δt):

| Grid | Cells | CPU (ms/step) | GPU (ms/step) | Speedup | VRAM |
|------|-------|--------------|--------------|---------|------|
| SP#4 (200×50×1) | 10 K | 10.5 | 1.5 | **7×** | 10 MB |
| Medium (200×200×5) | 200 K | 362 | 22 | **17×** | 193 MB |
| Large (500×500×10) | 2.5 M | ~4500 (est.) | 290 | **~16×** | 2.4 GB |

### 10.2 Adaptive vs fixed-step (GPU)

SP#4 Field A, 0.3 ns: GPU RK45 (1047 acc. steps, 2.2 s) is **3.7× faster** than GPU RK4 (6000 steps,
8.2 s) and **7.4× faster** than CPU RK45, at identical accuracy.

### 10.3 Cross-solver throughput (ms per field-eval)

Because solvers use different-order integrators (RK4 = 4, DOPRI5 = 6, Heun = 2 evals/step), the fair metric
is ms per field-evaluation. All codes with the same fixed-step Heun scheme
(float32, RTX 5060 Ti, v1.3.0; `benchmarks/results/heun_matched/`):

| Grid | cells | CS cuFFT_f32 | mumax3 | MuMax-CO (graph) | mumax+ |
|---|---|---|---|---|---|
| 200×50×1 (SP#4) | 10 K | **0.042** | 0.232 | 0.048 | 0.397 |
| 128×128×4 | 65 K | 0.151 | 0.310 | **0.124** | 0.510 |
| 180×180×4 | 130 K | 0.341 | 0.397 | **0.242** | 0.701 |
| 256×256×4 | 262 K | 0.673 | 0.555 | **0.435** | 1.030 |
| 300×300×6 | 540 K | 1.92 | 1.61 | **1.49** | 2.53 |
| 500×500×10 | 2.5 M | 12.4 | 11.1 | **11.0** | 14.4 |
| 1024×1024×1 | 1.05 M | 2.19 | 1.28 | **1.22** | 2.48 |

- About 10 K cells → Claude-SD `f32` is fastest (5.5× vs mumax3 on this host, 2.0–2.4× on two Linux hosts).
- Larger grids → MuMax-CO, and above the crossover (0.13–0.2 M cells in 3-D) mumax3, are faster.
- `f32` is 4–6× faster than `f64` at large 3-D sizes (Blackwell Tensor-Core FFT).
- Finite-T (Heun↔Heun): Claude-SD 2.3× faster than mumax3 at SP#4, mumax3 1.15× faster at 0.2 M cells.

---

## 11. Example gallery

The `notebooks/` directory holds runnable `*.py` scripts (many mirror the mumax3 examples):

| Notebook | Topic |
|---|---|
| `01_sp4_dynamics.py` | SP#4 CPU dynamics + ⟨m⟩(t) trajectory |
| `02_sp1_phase_diagram.py` | SP#1 vortex/single-domain phase diagram |
| `03_thermal_sp4.py` | SP#4 at T = 300 K (SLLG, Heun) |
| `04_sp4_gpu.py` | SP#4 GPU + CPU/GPU comparison |
| `05_thermal_gpu.py` | GPU SLLG (HeunIntegratorGPU) |
| `06_sp3_hysteresis.py` | SP#3 hysteresis loop |
| `07_hysteresis.py` | mumax3 "hysteresis" example (512×128×4 nm strip) |
| `08_stt_switching.py` | Slonczewski STT switching (|J_c| ≈ 0.9×10¹² A/m²) |
| `09_initial_magnetization.py` | four initial states relaxed to local minima |
| `10_skyrmion_dynamics.py` | DMI skyrmion |
| `13_fmr_spectrum.py` | FMR spectrum |
| `15_spinwave_dispersion.py` | spin-wave dispersion |
| `17_afm_and_zhangli.py` | AFM + Zhang–Li |
| `18_periodic_demag_gpu_bench.py` | periodic-BC demag GPU benchmark |

See the `notebooks/` folder for the full set; mumax3 `.mx3` equivalents live in `notebooks/mx3/`.

---

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| `import micromag` fails on GPU build | Call `os.add_dll_directory(...CUDA/bin/x64)` **before** importing. |
| `mm.cuda_available()` is `False` | You imported the CPU build's module; point `sys.path` at a `windows-msvc-cuda*` build. |
| CMake configure fails: generator not found | Edit `"generator"` in `CMakePresets.json` to your VS version (e.g. `Visual Studio 17 2022`). |
| Skyrmion charge `Q` differs run-to-run / by build | Near the metastability boundary `Q` is precision-sensitive — use `f64` (cuFFT) as reference; see `benchmarks/RESULTS_2026.md`. |
| Hysteresis / relaxation never converges | Use `RelaxGPU` (torque threshold) for non-uniform states; for stiff DMI textures use `MinimizeGPU` or raise `max_steps`. |
| RK45 step size reaches minimum | Solution too stiff: loosen `atol`/`rtol`, reduce `dt_max`; with α ≥ 0.5, `dt_max = 5×10⁻¹²` s is reliable. |
| STT switching not observed | Check current sign (J < 0 ⇒ AP→P) and |J| > |J_c|; with low α, precessional switching takes longer. |
| GPU hangs / wrong results | Verify CUDA DLLs on path; check VRAM (200 K cells ≈ 200 MB, 2.5 M ≈ 2.4 GB); a `cudaDeviceSynchronize` error means VRAM exhaustion or launch failure. |
| mumax3 thermal run panics (`CURAND_LENGTH_NOT_MULTIPLE`) | mumax3 needs an even cell count for `Temp>0`; Claude-SD handles a single cell directly. |
| FFTW plan creation fails (CPU) | Ensure nx, ny, nz ≥ 2; FFTW_ESTIMATE + FFTW_UNALIGNED are used. |

---

## Appendix A — mumax3 `.mx3` API coverage

`micromag.mx3` (§4.6) interprets a **subset** of the mumax3 scripting language on the Claude-SD
engine — it does **not** run mumax3. Defaults (e.g. `Msat = 0`, `alpha = 0`, `Pol = 1`, no `anisU`), units,
shapes, variable scopes and initial configurations follow mumax3.

**A statement that cannot be honoured stops the script** with `Mx3Error`, the line number and exit code 1.
A script that reaches its end was therefore executed completely. This includes misspelt names, values of
settings that are not implemented (`Temp = 300`), and outputs that cannot be written (`save(B_demag)`).
A setting at its neutral value (`Temp = 0`) is accepted. With `strict=False` / `--lenient` the statement is
reported as `[mx3 warning] line N: …` and skipped; the result can then differ from mumax3.

```bash
python -m micromag.mx3 script.mx3 [outdir] [--cpu] [--lenient]
```

### Supported

Grid (`SetGridSize` / `SetCellSize` / `SetMesh`); `Msat` / `Aex` / `alpha` / `Ku1` / `anisU` / `Dind` / `Dbulk` /
`B_ext` (also as a function of `t`) / `EnableDemag`; initial states (`uniform` / `vortex` / `antivortex` /
`twodomain` / `NeelSkyrmion` / `BlochSkyrmion` / `RandomMag` / `RandomMagSeed`, `m.SetCell`,
`m.LoadFile("file.ovf")` — mesh must match, path relative to the working directory); regions (`defregion`,
`Msat` / `Aex` / `Ku1` / `anisU` / `alpha` `.SetRegion`, `m.SetRegion` with any initial state); Zhang–Li torque
(`J`, `Pol`, `xi`); shapes + `setgeom`; solver (`MaxErr` / `MaxDt` / `MinDt` / `FixDt` / `SetSolver`); `relax` /
`minimize` / `run` / `steps` (`minimize()` warns if the total energy ends above its starting value, see §7.4);
output (`save(m)` / `saveas` / `autosave` / `tableSave` / `tableAutoSave` / `tableAdd` of `E_*` and `B_ext` /
`tableAddVar`); `for` / `if`-`else`; `print`, `expect`, `expectV`; energies, parameters, `t`, `m.average()` and
`m.comp(i).average()` in expressions. (Full list: the `micromag.mx3` module docstring.)

### Known differences from mumax3

| Topic | Here | mumax3 |
|---|---|---|
| Gyromagnetic ratio | 1.76086 × 10¹¹ rad/(T s), fixed | 1.7595 × 10¹¹ (`GammaLL`); precession here is 0.08 % faster |
| `SetSolver(n)` | error-controlled Dormand–Prince RK45 for every `n`; with `FixDt`, 1, 2, 4 and −1 use RK4 (notice printed) | one scheme per number |
| `relax()` | damped LLG without precession, fixed step, torque threshold 1 A/m (warning if not reached) | RK23, energy then torque criterion |
| Zhang–Li torque in the outermost cells | one-sided derivative (m₁−m₀)/Δx | (m₁−m₀)/(2Δx) |
| `RandomMag()` | reproducible, but other random numbers | seed 0 |
| Symmetric starting states | `minimize()` in float64 can stop on a saddle that mumax3 leaves through float32 noise; tilt the initial state slightly | |

### Not implemented (or partial) in the `.mx3` interpreter

| mumax3 API | Status in `micromag.mx3` | Available via Claude-SD Python API? |
|---|---|---|
| `setgeom(...)` on the **GPU** backend | Partial — `minimize()` (BB with a mask; empty cells have m = 0, Ms = 0); `relax()` also runs the BB minimiser (warning); `run()` / `steps()` stop — use `gpu=False` / `--cpu` | Yes — geometry masks (`set_mask`) on CPU & GPU |
| `SetPBC(nx, ny, nz)` | Error; in lenient mode **approximated**: the demag becomes periodic along **all three** axes with the k = 0 mode removed (no thin-film N_z), repetition counts are ignored, exchange/DMI keep Neumann boundaries | `DemagFieldPeriodic(GPU)`, periodic `ExchangeField` |
| `Msat = 0` regions | `minimize()` as in mumax3 (no exchange into an Ms = 0 cell, no moment in the demag); `run()` / `steps()` stop — use `setgeom` | Same via `MaterialField3D` |
| Per-region `alpha` | CPU backend only | CPU only |
| Time-dependent settings other than `B_ext`, also through `SetRegion` | Error | Set the value between steps |
| Per-region `Dind` / `Dbulk` / `xi` / `Pol` / `J`; `Dind` with per-region `Aex`; `J` with per-region `Msat` | Error | `set_D_field` for DMI |
| `J` during `relax()` / `minimize()` | Error (mumax3 includes the torque there) | No |
| `Temp` | Error | Yes — `HeunIntegrator(GPU)` with `T_K`, `DepondtMertensGPU` |
| Slonczewski torque (`FixedLayer`, with `Lambda`, `EpsilonPrime`, …) | Error when `FixedLayer` is non-zero | Yes — `SlonczewskiSTT(GPU)`, `SpinOrbitTorque(GPU)` |
| `Ku2`, `Kc1`/`Kc2`/`Kc3`, `B1`/`B2` + strain, `frozenspins`, `NoDemagSpins`, `OpenBC`, `DoPrecess`, `EdgeSmooth` | Error unless neutral | Mostly (`Material.Ku2`, `CubicAnisotropyField`, `MagnetoelasticField`, `open_bc`, `FrozenIntegrator`) |
| `AddFieldTerm` / `AddEdensTerm` (custom field/energy terms) | Error | Via C++ (`IEffectiveField`) + binding |
| Shape methods (`.transl`, `.sub`, `.repeat`, …), `ext_*`, grains, `Crop`, `Shift` | Error | `voronoi_grains()`, `poisson_disk_grains()`, NumPy masks |
| Saving or tabulating quantities other than `m`, `E_*`, `B_ext` | Error | Python API + NumPy |
| `Snapshot`, `OutputFormat`, `DemagAccuracy`, `Headroom` | Ignored with a warning (no effect on the physics) | — |
| `RunWhile(cond)`, `for … range`, user-defined `func` | Error | Loop in Python |

> The Claude-SD **Python API** (§8) is the recommended route for anything the script interpreter doesn't
> cover — it exposes the full engine (all effective fields, spin torques, integrators, per-cell materials,
> geometry, and analysis helpers). For features absent from both (e.g. VCMA, geometry transforms), see
> [§5 — extending the engine with Claude Code](#5-using--extending-claude-sd-with-claude-code).

---

*License: GPLv3. Issues & contributions welcome. Build/architecture reference: `CLAUDE.md`. Full benchmark
methodology and results: `benchmarks/RESULTS_2026.md`.*
