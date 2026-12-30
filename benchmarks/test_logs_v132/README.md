# Catch2 test record at v1.3.2 + audit fixes (SI L341–343) — 2026-12-30

Audit item B6: no archived GPU test log for v1.3.2.

- Commit `17e9310`, branch `fix/audit-20261230`; host: local Windows PC, NVIDIA GeForce RTX 5060 Ti
  (driver 610.88), 2026-12-30 20:37–20:42 KST. Functional runs, not timed.
- Binaries were not rebuilt. `unit_tests_gpu.exe` (18:13) is newer than every commit.
  `unit_tests.exe` (17:01) predates `a669d51` (17:02), but that commit changes no C++ source
  or C++ test: in `CMakeLists.txt` only the version string (v1.3.2), otherwise Python and benchmark
  files; no later commit touches `src/`, `include/` or `tests/` C++ files, and the working tree has
  no changes there.
- GPU build: `build/windows-msvc-cuda` (CMakeCache: `MICROMAG_FLOAT32=OFF`, `MICROMAG_VKFFT=OFF`
  → float64 cuFFT; `MICROMAG_CUDA_ARCHS=release`).

| file | command | result |
|---|---|---|
| `cpu_unit_tests_summary_20261230.txt` (last 15 lines) | `build/windows-msvc/bin/Release/unit_tests.exe` | All tests passed (35,769 assertions in 278 test cases) |
| `gpu_unit_tests_full_20261230.txt` (full output) | `build/windows-msvc-cuda/bin/Release/unit_tests_gpu.exe` | All tests passed (9,380 assertions in 188 test cases) |

Only the float64 cuFFT GPU build was run; the other three GPU builds (f32, VkFFT) were not.
