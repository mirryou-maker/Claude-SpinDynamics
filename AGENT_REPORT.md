# AGENT_REPORT: anisotropic interfacial DMI (Dx, Dy)

Start: Wed Dec 16 11:46:40 2026 (local clock)   End: Wed Dec 16 12:03:40     2026

## What was added
- **CPU**: `AnisotropicInterfacialDMIField(Dx, Dy)` in `include/micromag/dmi.hpp`, `src/dmi.cpp`.
  Energy w = Dx(mz dx mx - mx dx mz) + Dy(mz dy my - my dy mz); field
  H = (2/mu0 Ms)(Dx dx mz, Dy dy mz, -(Dx dx mx + Dy dy my)). Same stencils, free-boundary condition
  (per axis: Dx at x faces, Dy at y faces, incl. vacuum/GeomMask neighbours), layered-grid energy, `open_bc`,
  per-cell Ms (`set_material_field`) as `InterfacialDMIField`. Also `energy`, `energy_density`, `name`.
- **GPU**: `AnisotropicInterfacialDMIFieldGPU(grid, Dx, Dy)` in `include/micromag/dmi_gpu.hpp`, `src/dmi_gpu.cu`
  (new kernel `aniso_interfacial_dmi_kernel`). Implements IEffectiveFieldGPU (`accumulate_gpu_ptr`, `set_stream`,
  `bump_revision` in every setter so CUDA graphs are re-captured) -> works in `FieldSumGPU` with RK4/RK45/Heun/Relax.
  Host `accumulate`, `energy`/`energy_density` (CPU delegate; exact since energy is Ms independent).
- **Python**: `micromag.AnisotropicInterfacialDMIField`, `micromag.AnisotropicInterfacialDMIFieldGPU`
  (properties Dx, Dy, open_bc, has_material_field; set/clear_material_field; energy, energy_density), exported in `__init__.py`
  (`python/bind_dynamics.cpp`, `python/bind_gpu.cpp`).
- CLAUDE.md: new table row, test counts updated. Example/physics check: `examples/antiskyrmion_d2d.py` (`--gpu` option).

## Tests added (tag `[aniso_dmi]`)
CPU (tests/test_dmi.cpp, 6 cases, 2035 assertions): Dx=Dy equals InterfacialDMI (field, both BC modes, nz=2, dx!=dy, energy,
energy density; to 1e-12); field = -(1/mu0 Ms V) dE/dm by finite differences with Dx!=Dy (interior cells, all 3 components);
x/y independence and additivity H(Dx,Dy)=H(Dx,0)+H(0,Dy) in both BC modes, Dx-only part equals isotropic x part;
cycloid energy density = D sin(k d)/d along x and opposite sign along y for Dx=-Dy; per-axis free-boundary edge canting;
zero constants/name/accessors/per-cell Ms.
GPU (tests/test_dmi_gpu.cpp, 4 cases, 533 assertions): GPU==CPU for 4 (Dx,Dy) combos x both BC modes on 12x10x3 grid (incl. energy);
Dx=Dy equals InterfacialDMIFieldGPU; per-cell Ms + clear + zero constants; usable in FieldSumGPU with RK4IntegratorGPU
(Dx=Dy trajectory equals isotropic, D2d differs, |m|=1 kept).

## Full suites
- CPU (windows-msvc Release): `unit_tests` All tests passed (35769 assertions in 278 test cases) (272 old + 6 new).
- GPU (windows-msvc-cuda Release): `unit_tests_gpu` All tests passed (9380 assertions in 188 test cases) (184 old + 4 new).
- Python module built for both presets; classes import and run.

## Physics check (examples/antiskyrmion_d2d.py; PMA film Ms=6e5, A=1.5e-11, K=0.6e6, D=3 mJ/m^2, 72x72x1 cells of 3.5 nm, alpha=0.2, 0.5 ns, demag on)
- Dx=Dy: both the skyrmion seed and the antiskyrmion seed relax to the same skyrmion, Q = -0.869 / -0.863.
- Dx=-Dy: both seeds relax to the antiskyrmion, Q = +0.863 / +0.869. (Sign: this code's convention gives Q=-1 to the charge=+1,pol=-1 Neel skyrmion.)
  CPU and GPU runs gave identical numbers. So D2d selects antiskyrmions, isotropic DMI selects skyrmions, as expected.

## Choices / notes
- Named `AnisotropicInterfacialDMIField` (not "D2d") since Dx, Dy are general. Not wired into the mx3 runner (not asked).
- GPU version supports uniform Dx, Dy and per-cell Ms only; no per-cell D field (the energy delegate would otherwise need it).
- Free-boundary condition generalised per axis (the boundary condition at an x face involves only Dx, derived from the x part of the energy);
  this is my derivation, validated only through Dx=Dy equivalence and the per-axis edge test, not against an external code (mumax3 has no such term).
- Full builds were very slow on this machine (CPU build several hours); no benchmarks were run (no timing claims).
- Nothing pushed, no PRs; no unresolved problems.
