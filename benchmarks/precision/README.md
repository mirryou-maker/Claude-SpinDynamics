# Float32 vs float64 wall-velocity study: provenance

- Scripts: `dw_steady.py` (Claude-SD f32, f32 compensated, f64), `dw_steady_mumax3.py` (mumax3).
- Records: `steady_f64.json`, `steady_f32.json`, `steady_f32comp.json`, `steady_mumax3.json` and
  the matching `.log` files; controls in `control_m10/`.
- Claude-SD version: the runs and the compensated-update option entered the repository together in
  commit `7651f29` (2026-11-27, v1.1.0). The JSON files record the build folder and precision, not
  the commit. They were not repeated on later versions.
- mumax3 version: the script calls the Windows 3.11.1 release binary (`mumax 3.11.1
  [windows_amd64 go1.22.4(gc) CUDA-12.9]`, as printed in `../sp4_200x50/sp4_200x50.out/log.txt` by
  the same installation). `steady_mumax3.json` itself does not store the version string.
- GPU: RTX 5060 Ti, Windows 11.

## Adaptive-step control (2026-12-15)

- Script: `dw_steady_rk45.py` (same wall, fields and windows as `dw_steady.py`, but Claude-SD's adaptive
  Dormand-Prince `RK45IntegratorGPU` for relaxation and driven runs; atol 1e-5, rtol 0; Claude-SD uses an RMS
  error norm, mumax3 a maximum norm, so equal tolerances do not give equal steps).
- Records: `adaptive_control/rk45_f64_atol1e-5.json`, `adaptive_control/rk45_f32_atol1e-5.json` and `.log`.
- Claude-SD v1.3.1 (`c59122f` source, Windows builds `windows-msvc-cuda` and `windows-msvc-cuda-f32` rebuilt
  2026-12-15), RTX 5060 Ti. Correctness run, not timed.
- Result: float64 adaptive equals float64 RK4 to 1e-7 at every field (mean step 2.0e-14 s). Float32 adaptive is
  5.4 / 1.8 / 0.5 % slow at 1 / 3 / 10 A/m with a zero-field drift of 2.10e-4 m/s; after subtracting the drift it
  agrees with float64 within 0.04 %. mumax3's adaptive deficit therefore follows the float32 drift, not the step
  control; mumax3's residual after drift subtraction (0.5-1.4 % at 1-30 A/m) is not explained by this test.
