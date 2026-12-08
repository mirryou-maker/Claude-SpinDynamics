| case | run | path used | steps (relax / minimize) | conv | RMS / max \|Δm\| vs mumax3 | ΔE/\|E\| | max\|m×H\| [A/m] | Q | warnings |
|---|---|---|---|---|---|---|---|---|---|
| p1_sp4 | mumax3 | — | 3558 / 26 | — | — | — | 62.2 | 0.000 | |
| | gpu64 | MinimizeBBGPU; RelaxGPU | 70400 / 15 | y / y | 3.4e-05 / 1.3e-04 | -7.9e-08 | 0.0518 | 0.000 |  |
| | gpu32 | MinimizeBBGPU; RelaxGPU | 73200 / 226 | **n** / y | 1.6e-05 / 8.6e-05 | -7.9e-08 | 3.66 | 0.000 | relax(): torque stopped decreasing at max|m x H| = 4.76 A/m  |
| | cpu64 | cpu minimize_bb; stepping | — / 239 | — / y | 3.0e-05 / 1.2e-04 | -7.9e-08 | 0.187 | 0.000 |  |
| p1_skx | mumax3 | — | 2862 / 10 | — | — | — | 338 | -0.819 | |
| | gpu64 | MinimizeBBGPU; RelaxGPU | 38600 / 12 | y / y | 5.4e-04 / 5.2e-03 | -1.0e-07 | 0.000419 | -0.820 |  |
| | gpu32 | MinimizeBBGPU; RelaxGPU | 42800 / 48 | **n** / y | 5.4e-04 / 5.3e-03 | -1.0e-07 | 4.92 | -0.820 | relax(): torque stopped decreasing at max|m x H| = 8.25 A/m  |
| | cpu64 | cpu minimize_bb; stepping | — / 111 | — / y | 5.4e-04 / 5.3e-03 | -1.0e-07 | 1.75 | -0.820 |  |
| p1_vortex | mumax3 | — | 519 / 30 | — | — | — | 177 | 0.471 | |
| | gpu64 | MinimizeBBGPU; RelaxGPU | 7200 / 12 | y / y | 9.7e-02 / 2.3e-01 | 7.8e-02 | 1.24e+05 | 0.470 | setgeom: geometry is only supported on the CPU backend; igno |
| | gpu32 | MinimizeBBGPU; RelaxGPU | 17000 / 10 | **n** / y | 9.7e-02 / 2.3e-01 | 7.8e-02 | 1.24e+05 | 0.470 | relax(): torque stopped decreasing at max|m x H| = 4.3 A/m (; setgeom: geometry is only supported on the CPU backend; igno |
| | cpu64 | cpu minimize_bb; stepping | — / 73 | — / y | 4.4e-05 / 1.2e-04 | -9.4e-08 | 0.636 | 0.471 |  |
| p1_skx_literal | mumax3 | — | 452 | — | — | — | 341 | -0.819 | |
| | gpu64 | MinimizeBBGPU | 44 | y | 1.6e-01 / 2.0e+00 | -1.2e-02 | 0.342 | 0.049 | m = neelskyrmion(...) approximated as uniform +z (use microm |
| | gpu32 | MinimizeBBGPU | 51 | y | 1.6e-01 / 2.0e+00 | -1.2e-02 | 0.432 | 0.049 | m = neelskyrmion(...) approximated as uniform +z (use microm |
| | cpu64 | cpu minimize_bb | 44 | y | 1.6e-01 / 2.0e+00 | -1.2e-02 | 0.342 | 0.049 | m = neelskyrmion(...) approximated as uniform +z (use microm |
| p2_ellipse | mumax3 | — | 328 | — | — | — | 132 | 0.000 | |
| | gpu64 | MinimizeBBGPU | 382 | y | 2.6e-01 / 7.8e-01 | 1.5e-01 | 1.89e+05 | 0.000 | setgeom: geometry is only supported on the CPU backend; igno |
| | gpu32 | MinimizeBBGPU | 582 | y | 2.6e-01 / 7.8e-01 | 1.5e-01 | 1.89e+05 | 0.000 | setgeom: geometry is only supported on the CPU backend; igno |
| | cpu64 | cpu minimize_bb | 247 | y | 6.3e-05 / 2.3e-04 | -1.2e-07 | 0.468 | -0.000 |  |
| p2_skx_disk | mumax3 | — | 342 | — | — | — | 343 | -0.825 | |
| | gpu64 | MinimizeBBGPU | 230 | y | 1.1e-01 / 3.9e-01 | 2.4e-02 | 1.94e+06 | -0.868 | setgeom: geometry is only supported on the CPU backend; igno |
| | gpu32 | MinimizeBBGPU | 324 | y | 1.1e-01 / 3.9e-01 | 2.4e-02 | 1.94e+06 | -0.868 | setgeom: geometry is only supported on the CPU backend; igno |
| | cpu64 | cpu minimize_bb | 251 | y | 7.5e-04 / 5.2e-03 | -3.0e-07 | 1.56 | -0.826 |  |
| p3_regions_example | mumax3 | — | 984 | — | — | — | 204 | -0.000 | |
| | gpu64 | MinimizeBBGPU | 259 | y | 7.5e-01 / 1.4e+00 | 2.6e-01 | 1.43e+05 | 0.001 |  |
| | gpu32 | MinimizeBBGPU | 1076 | y | 9.1e-01 / 2.0e+00 | 3.0e-02 | 1.37e+05 | -0.000 |  |
| | cpu64 | cpu minimize_bb | 257 | y | 7.4e-01 / 1.3e+00 | 2.4e-01 | 0.662 | 0.000 |  |
| p3_lowms | mumax3 | — | 490 | — | — | — | 71.4 | 0.000 | |
| | gpu64 | MinimizeBBGPU | 372 | y | 2.0e-02 / 8.0e-02 | 3.2e-03 | 3.35e+04 | 0.000 |  |
| | gpu32 | MinimizeBBGPU | 572 | y | 2.0e-02 / 8.0e-02 | 3.2e-03 | 3.35e+04 | 0.000 |  |
| | cpu64 | cpu minimize_bb | 361 | y | 2.6e-05 / 8.4e-05 | -7.6e-08 | 0.37 | 0.000 |  |
| p3_ms0_gap | mumax3 | — | 370 | — | — | — | 71.5 | 0.000 | |
| | gpu64 | MinimizeBBGPU | 426 | y | 2.1e-01 / 7.8e-01 | 8.1e-03 | 6.47e+04 | 0.000 |  |
| | gpu32 | MinimizeBBGPU | 716 | y | 2.1e-01 / 7.8e-01 | 8.1e-03 | 6.47e+04 | 0.000 |  |
| | cpu64 | cpu minimize_bb | 237 | y | 1.2e-01 / 4.7e-01 | 5.5e-03 | 9.53e+04 | 0.000 |  |
| p4_pbc_skx | mumax3 | — | 106 | — | — | — | 1.94e+06 | -0.000 | |
| | gpu64 | stepping (GPU+PBC fallback) | — | — | 7.7e-02 / 3.5e-01 | -1.6e-02 | 5.95e+04 | 0.033 |  |
| | gpu32 | stepping (GPU+PBC fallback) | — | — | 7.7e-02 / 3.5e-01 | -1.6e-02 | 5.95e+04 | 0.033 |  |
| | cpu64 | cpu minimize_bb | 71 | y | 7.7e-02 / 3.5e-01 | -1.6e-02 | 0.0544 | 0.033 |  |
| p4_pbc_py | mumax3 | — | 2954 | — | — | — | 0.63 | 0.000 | |
| | gpu64 | stepping (GPU+PBC fallback) | — | — | 1.4e+00 / 2.0e+00 | 3.6e+11 | 2.63e+04 | 0.000 |  |
| | gpu32 | stepping (GPU+PBC fallback) | — | — | 1.4e+00 / 2.0e+00 | 3.6e+11 | 2.63e+04 | 0.000 |  |
| | cpu64 | cpu minimize_bb | 136 | y | 1.4e+00 / 1.4e+00 | -9.7e-01 | 0.142 | 0.000 |  |
| p5_sp4_stop1e-4_s5 | mumax3 | — | 192 | — | — | — | 169 | 0.000 | |
| | gpu64 | MinimizeBBGPU | 159 | y | 1.3e-03 / 3.5e-03 | 7.6e-06 | 82.4 | 0.000 |  |
| | gpu32 | MinimizeBBGPU | 169 | y | 5.1e-04 / 1.1e-03 | 1.7e-06 | 65.3 | 0.000 |  |
| | cpu64 | cpu minimize_bb | 170 | y | 3.3e-04 / 9.7e-04 | 9.9e-07 | 320 | -0.000 |  |
| p5_sp4_stop1e-4_s20 | mumax3 | — | 253 | — | — | — | 63.5 | 0.000 | |
| | gpu64 | MinimizeBBGPU | 248 | y | 9.6e-05 / 2.6e-04 | -7.0e-09 | 9.43 | 0.000 |  |
| | gpu32 | MinimizeBBGPU | 227 | y | 1.9e-04 / 4.2e-04 | 1.1e-07 | 11.4 | 0.000 |  |
| | cpu64 | cpu minimize_bb | 228 | y | 5.5e-05 / 1.9e-04 | -1.1e-07 | 3.11 | -0.000 |  |
| p5_sp4_stop1e-5_s5 | mumax3 | — | 243 | — | — | — | 66 | 0.000 | |
| | gpu64 | MinimizeBBGPU | 249 | y | 5.3e-04 / 1.3e-03 | -2.3e-07 | 9.43 | 0.000 |  |
| | gpu32 | MinimizeBBGPU | 239 | y | 5.9e-04 / 1.4e-03 | -1.5e-07 | 10.8 | 0.000 |  |
| | cpu64 | cpu minimize_bb | 204 | y | 4.4e-04 / 1.1e-03 | -3.0e-07 | 17 | -0.000 |  |
| p5_sp4_stop1e-5_s20 | mumax3 | — | 336 | — | — | — | 65.7 | 0.000 | |
| | gpu64 | MinimizeBBGPU | 310 | y | 4.3e-05 / 1.5e-04 | -8.4e-08 | 0.429 | 0.000 |  |
| | gpu32 | MinimizeBBGPU | 290 | y | 1.7e-05 / 8.9e-05 | -8.0e-08 | 3.74 | 0.000 |  |
| | cpu64 | cpu minimize_bb | 276 | y | 4.1e-05 / 1.5e-04 | -8.4e-08 | 0.691 | -0.000 |  |
| p5_sp4_default | mumax3 | — | 480 | — | — | — | 62.2 | 0.000 | |
| | gpu64 | MinimizeBBGPU | 308 | y | 2.5e-05 / 8.2e-05 | -8.3e-08 | 0.49 | 0.000 |  |
| | gpu32 | MinimizeBBGPU | 362 | y | 3.5e-05 / 1.1e-04 | -8.3e-08 | 1.98 | 0.000 |  |
| | cpu64 | cpu minimize_bb | 268 | y | 2.6e-05 / 8.3e-05 | -8.3e-08 | 1.11 | -0.000 |  |
| p5_sp4_wall | mumax3 (ref: p5_sp4_default) | — | 480 | — | — | — | 62.2 | 0.000 | |
| | gpu64 | MinimizeBBGPU | 129 | **n** | 3.5e-03 / 9.1e-03 | 4.0e-05 | 617 | 0.000 | minimize(): not converged after 129 steps |
| | gpu32 | MinimizeBBGPU | 135 | **n** | 2.5e-02 / 7.4e-02 | 1.6e-03 | 1.38e+03 | 0.000 | minimize(): not converged after 135 steps |
| | cpu64 | cpu minimize_bb | 22 | **n** | 1.9e-01 / 6.9e-01 | 1.2e-01 | 4.08e+05 | -0.000 | minimize(): not converged after 22 steps |
| p5_skx_stop1e-4_s5 | mumax3 | — | 201 | — | — | — | 330 | -0.820 | |
| | gpu64 | MinimizeBBGPU | 135 | y | 7.2e-04 / 7.0e-03 | -8.0e-08 | 357 | -0.820 |  |
| | gpu32 | MinimizeBBGPU | 151 | y | 1.0e-03 / 9.9e-03 | -6.5e-08 | 529 | -0.820 |  |
| | cpu64 | cpu minimize_bb | 135 | y | 7.2e-04 / 7.0e-03 | -8.0e-08 | 357 | -0.820 |  |
| p5_skx_stop1e-4_s20 | mumax3 | — | 202 | — | — | — | 323 | -0.819 | |
| | gpu64 | MinimizeBBGPU | 163 | y | 5.9e-04 / 5.7e-03 | -9.8e-08 | 54.2 | -0.820 |  |
| | gpu32 | MinimizeBBGPU | 208 | y | 5.4e-04 / 5.3e-03 | -9.8e-08 | 29.1 | -0.820 |  |
| | cpu64 | cpu minimize_bb | 163 | y | 5.9e-04 / 5.7e-03 | -9.8e-08 | 54.2 | -0.820 |  |
| p5_skx_stop1e-5_s5 | mumax3 | — | 199 | — | — | — | 323 | -0.819 | |
| | gpu64 | MinimizeBBGPU | 176 | y | 5.0e-04 / 4.9e-03 | -1.0e-07 | 11.4 | -0.820 |  |
| | gpu32 | MinimizeBBGPU | 203 | y | 5.4e-04 / 5.3e-03 | -1.0e-07 | 30.9 | -0.820 |  |
| | cpu64 | cpu minimize_bb | 176 | y | 5.0e-04 / 4.9e-03 | -1.0e-07 | 11.2 | -0.820 |  |
| p5_skx_stop1e-5_s20 | mumax3 | — | 268 | — | — | — | 340 | -0.819 | |
| | gpu64 | MinimizeBBGPU | 238 | y | 5.3e-04 / 5.2e-03 | -1.0e-07 | 0.83 | -0.820 |  |
| | gpu32 | MinimizeBBGPU | 254 | y | 5.4e-04 / 5.3e-03 | -1.0e-07 | 7.84 | -0.820 |  |
| | cpu64 | cpu minimize_bb | 220 | y | 5.3e-04 / 5.2e-03 | -1.0e-07 | 0.0601 | -0.820 |  |
| p5_skx_default | mumax3 | — | 444 | — | — | — | 342 | -0.819 | |
| | gpu64 | MinimizeBBGPU | 230 | y | 5.4e-04 / 5.2e-03 | -1.0e-07 | 0.841 | -0.820 |  |
| | gpu32 | MinimizeBBGPU | 324 | y | 5.4e-04 / 5.3e-03 | -1.0e-07 | 5.47 | -0.820 |  |
| | cpu64 | cpu minimize_bb | 211 | y | 5.3e-04 / 5.2e-03 | -1.0e-07 | 1.65 | -0.820 |  |
| p5_skx_wall | mumax3 (ref: p5_skx_default) | — | 444 | — | — | — | 342 | -0.819 | |
| | gpu64 | MinimizeBBGPU | 110 | **n** | 2.2e-03 / 2.2e-02 | 2.3e-08 | 7.11e+03 | -0.821 | minimize(): not converged after 110 steps |
| | gpu32 | MinimizeBBGPU | 119 | **n** | 4.7e-03 / 4.3e-02 | 2.2e-06 | 3.53e+04 | -0.824 | minimize(): not converged after 119 steps |
| | cpu64 | cpu minimize_bb | 22 | **n** | 1.7e-01 / 1.3e+00 | 9.6e-04 | 8.88e+04 | -0.872 | minimize(): not converged after 22 steps |
| p7_sp4_descent | mumax3 (ref: p5_sp4_default) | — | 480 | — | — | — | 62.2 | 0.000 | |
| | gpu64 | descent:MinimizeGPU | — | — | 3.2e-05 / 9.7e-05 | -8.2e-08 | 0.805 | 0.000 |  |
| | gpu32 | descent:MinimizeGPU | — | — | 1.3e-03 / 3.4e-03 | 3.9e-06 | 57.9 | 0.000 |  |
| | cpu64 | descent:stepping | — | — | 3.3e-02 / 1.0e-01 | 2.7e-03 | 2.61e+03 | 0.000 |  |
