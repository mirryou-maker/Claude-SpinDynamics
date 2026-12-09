# Minimizer benchmark, 2026-12-09 (phase D) — findings

Host: RTX 3070 Ti, driver 580.196.07, rebooted 08:15 KST, idle at start (env_start.txt) and
inside a bench_guard lock (08:17–09:13). Code: master b21fcb9 (tar copy, `_sync_rev.txt`;
env_start's git line is empty because the copy has no .git). mumax3 3.11.1 (float32).
All final states re-evaluated by one Claude-SD float64 evaluator (eval.log, results.json).

## Timing (solver-only, s)

| case | CS BB f64 | CS BB f32 | mx3 Minimize | CS relax f64 | CS relax f32 | mx3 Relax | CS MinimizeGPU f64 |
|---|---|---|---|---|---|---|---|
| strip_Py | 3.92 | 1.06 | 1.16 | 111.1 | 16.0 | 20.6 | 127.7 |
| strip_Co | 29.8 | 10.3 | 9.93 | 1169 | 166 | 129 | 1361 |
| sp4_S | 0.08 | 0.05 | 0.17 | 3.27 | 0.80 | 2.52 | 4.18 |
| skx_K5_D2 | 0.02 | 0.31 * | 0.11 | 0.07 | 0.04 | 0.20 | 0.11 |
| skx_K3_D4 | 0.29 | 0.40 | 1.06 | 16.4 | 7.5 | 11.7 | 22.3 |
| skx_K6_D6 | 0.35 | 0.35 | 1.53 | 18.5 | 5.2 ** | 0.82 ** | 24.7 |
| skx_K2_D6 | 1.77 | 1.46 | 1.56 | 10.7 | 22.2 | 1.73 | 14.7 |

\* stopped on a saddle (see 2). \*\* stopped before reaching the torque target (see 4).

## Findings

1. **Speed.** CS BB f32 vs mumax3 Minimize (both float32): same time and step count within
   ~10% on the strips (1.06/1.16 s, 10.3/9.93 s); 1.1–4.3× faster on sp4_S and three skyrmion
   points; 2.7× slower at skx_K5_D2 (finding 2). On the strips CS BB f64 is 28–46× faster
   than the CS relaxer and monotone minimizer (f64).
2. **f32 BB saddle stop, deterministic seed.** skx_K5_D2 csd_bb_f32: E = +1.46e-15 J vs
   −7.94e-17 J for every other solver, RMS|Δm| = 1.414 (in-plane state on a PMA film),
   "converged" by the |Δm| stop with max|m×H| = 9.9 A/m. Same mechanism as the 100-seed
   perturbation study (f32 4/100, mumax3 1/100, f64 0/100). f64 BB is correct here.
3. **skx_K2_D6 (D above the critical DMI of K_eff, K_eff = 0.27 MJ/m3 > 0) has several minima.** Energies (1e-17 J): CS BB f64 −5.1356
   (lowest), CS relax/MinimizeGPU f64 & relax f32 −5.1099 (same state, RMS 1e-5 apart),
   CS BB f32 −5.1112, mumax3 Minimize −5.0381, mumax3 Relax −5.0099. No common answer; this
   is the labyrinth region already reported as solver-dependent.
4. **Early stops.** CS relax f32 at skx_K6_D6 stalled at 273 A/m (converged=false, RMS 0.11,
   ΔE/E 1e-5). mumax3 Relax at skx_K6_D6 stopped at 5.8e3 A/m (evaluated), RMS 0.60,
   ΔE/E 3e-4 — mumax3 Relax's f32 stop is the weaker of the two here.
5. **strip_Co:** all solvers agree in E to 5e-6 relative; states differ in wall position
   (RMS 0.04–0.12 vs mumax3 Minimize; CS relax/MinimizeGPU/mx3 Relax mutually 0.037).
6. **Cross-code torque is not comparable.** mumax3 final states show max|m×H| ≈ 100–600 A/m
   in the CS evaluator, while mumax3's own maxtorque after Minimize (sp4_S) is 3.4e-6 T =
   2.7 A/m. Raising mumax3 DemagAccuracy 6→10→14 lowers the CS-evaluated torque
   124→94→73 A/m (mumax3's own torque stays ≈3 A/m), so the demag-kernel difference is
   part of it; the remainder is not yet identified. Compare energies and states across codes,
   not torques. (tq/ check on the host, not a timing run.)
