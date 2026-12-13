# Does float32 limit a low-damping ringdown?

Question: is there a practical micromagnetic task where single precision (mumax3 is float32
only; Claude-SD offers both) gives a wrong answer that float64 gets right?

Test: free ringdown of a YIG-like film, alpha = 1e-5. 32 x 32 x 1 cells of 5 nm, Ms = 140 kA/m,
A = 3.65 pJ/m, B = 100 mT along x, start tilted 2 deg out of plane, no anisotropy. Fixed-step RK4
(same algorithm in all codes), 100 ns. Extract the damping from the decay of the precession
envelope; compare float64 (reference), float32 and mumax3 3.11 (float32), at two time steps.

Written before running (falsification): if float32 and mumax3 give the float64 decay rate within
5 % at both time steps, this case does not show a need for float64 and is not used as an argument.

Files: `ringdown_csd.py` (Claude-SD, any build), `ringdown.mx3` (mumax3), `analyse.py`.
This is an accuracy test, not a timing benchmark.

## Result (2026-12-12, RTX 5060 Ti; mumax3 3.12 local, 3.11.1 on an RTX 3070 Ti)

Decay rate Gamma of the envelope, relative to Claude-SD float64 at the same dt
(fit standard error 1.2 % for every run; the runs share one trajectory, so differences
between them are much better resolved than that):

| Run | Gamma [1/s] | ratio |
|---|---|---|
| Claude-SD float64, dt 1e-13 / 2.5e-14 | 3.0664e5 / 3.0664e5 | 1 / 1 |
| Claude-SD float32, dt 1e-13 / 2.5e-14 | 3.0666e5 / 3.0666e5 | 1.0001 / 1.0001 |
| mumax3 3.12 RK4, dt 1e-13 / 2.5e-14 | 3.0769e5 / 3.0800e5 | 1.0034 / 1.0044 |
| mumax3 3.11.1 RK4, dt 1e-13 | 3.0766e5 | 1.0033 |
| mumax3 RK45 default (3.12 / 3.11.1) | 3.0781e5 / 3.0821e5 | — |

Final <m> float32 vs float64: differences of 3e-6.

**Verdict: falsified.** float32 and mumax3 are within 0.5 % of float64 at both time steps, so this
case does not show a need for float64 and is not used as an argument. (The 0.3-0.4 % mumax3 offset
also appears at the larger dt; its cause was not investigated.)
