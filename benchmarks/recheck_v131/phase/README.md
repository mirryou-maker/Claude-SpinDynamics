# Skyrmion D-K phase diagram: recheck with release v1.3.1

Re-runs the Claude-SD side of the SI phase diagram (Fig. S-phaseshow) with v1.3.1. The mumax3 side
does not depend on the Claude-SD version and is reused (`mumax3_minimize_phase_cache_20260725.json`,
`../../recheck_72ab9b3/phase_dyn/mumax3_phase_dyn_mx_*_jul25.json`).

- `make_phase_dyn_chunk.py`: full LLG at alpha = 0.05 for 30 ns, RK45IntegratorGPU, one K row per job.
- `phase_relax_minimize.py`: MinimizeBBGPU (mumax3 Minimize() algorithm) and RelaxGPU.
- `job_tmpl.sh`, `submit.sh`, `resubmit.sh`: PBS jobs (Tesla P100, CUDA 12.4, sm_60/70 build).
- `compare.py` -> `summary_v131.json`: agreement with mumax3 and with the v1.3.0 results.

Results (classification by |Q|; reference = mumax3 final states, same 2nd-order Q estimator):

| Run | GPU | class agree | abs(dQ) < 0.05 | median abs(dQ) |
|---|---|---|---|---|
| dynamics f64, v1.3.1 | P100 | 64/64 | 63/64 | 8.5e-6 |
| BB f64, v1.3.1 | P100 | 62/64 | 54/64 | 1.8e-5 |
| BB f32, v1.3.1 | P100 | 61/64 | 51/64 | 1.3e-5 |
| BB f64 and f32, v1.3.1 | RTX 5060 Ti | 62/64 | 51/64 | 1.8e-5 |
| RelaxGPU f64, v1.3.1 | P100 | 61/64 | 53/64 | 1.4e-5 |

- On the same GPU (RTX 5060 Ti; `phase_v131_local5060_*.json`), v1.3.1 reproduces the v1.3.0
  minimized Q bit for bit in both precisions.
- Dynamics and RelaxGPU on the P100 agree with the earlier runs to 2.3e-4 and 0.04 in Q, with the same
  classification.
- The BB results on the P100 differ from the RTX 5060 Ti at 7 (f64) and 9 (f32) cells. All of these lie
  above D_c(K_eff), the multi-domain region, where different descent paths settle into different metastable
  textures.
