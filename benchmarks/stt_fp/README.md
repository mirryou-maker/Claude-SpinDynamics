# benchmarks/stt_fp

Scripts for the Fokker-Planck comparison of the batched finite-temperature
STT switching probability (main-text Fig. 6a).

- `fp_axial.py`: axial Fokker-Planck solver, with the O(1/Delta) self-test.
- `run_stt_fp_compare.py`: runs the comparison and writes `stt_fp_compare.json`.

**Which record the paper uses.** The values in Fig. 6a and in the text
(chi^2 = 21.7 over 26 currents) come from
`benchmarks/batched_finite_T/out/stt_fp_compare.json` (run at fdd90d9,
micromag 1.1.1). The `stt_fp_compare.json` in this folder is an earlier run
(2026-11-30, micromag 0.1.0, chi^2 = 21.0). It is kept for the record and is
not the source of any number in the paper.
