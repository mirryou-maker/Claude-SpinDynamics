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
