*(English translation; the original Korean text is in README.ko.md.)*

> **Archived pre-fix record.** This folder was `benchmarks/layered_psw_check/`. Its finite-temperature
> results (P_sw, χ² = 67, probit widths) were produced with the stride-1 Philox build and are invalid; see
> `../README.md`. The current layered 300 K results are in `../../batched_finite_T/layered/`. The T = 0
> check (`jc0_*`) uses no thermal noise and is unaffected, but is not cited by the paper.

# Layered-z P_sw discrepancy investigation (2026-12-01)

Target: worktree `D:\Claude-Code-R\Claude-SD-layered` (branch `feat/layered-z`, c303684), GPU module
`build/windows-msvc-cuda/python`, RTX 5060 Ti (for functional verification, shared GPU). Run with `D:\anaconda3\python.exe`
(the project `.venv` numpy is broken).

## Conclusion

Not a bug. The difference between the layered grid and the uniform grid is a **grid dependence of the finite-temperature result on the number of z layers (number of thermal modes)**.
Layered (1,2) nm agrees statistically with uniform 1.5 nm × 2, which has the same number of layers (χ² = 1.7/7, p = 0.97),
and differs from uniform 1 nm × 3 (χ² = 67/7). The uniform grid itself shows a P_sw curve that broadens monotonically
as dz → 0.5 nm and does not converge.

## Files

| File | Content |
|---|---|
| `common.py` | Common setup (same physics as test (v)) |
| `det_check.py` | Same seed: layered path with a 1 ulp thickness difference vs uniform (T = 0, 300 K) → max\|Δm\| 3.6e-13 |
| `jc0_check.py`, `jc0_results.json`, `jc0_log.txt` | T = 0 switching time / Jc0: all 6 grids agree within 5 ps, Jc0(2 ns) = 1.36e11 |
| `psw_stats.py`, `psw_extra.py`, `psw_cubic.py`, `psw_results.json` | P_sw(J) statistics (512–1024 replicas per J) |
| `eq_check.py`, `eq_results.json` | J = 0 equilibrium fluctuations (with demag) |
| `eq_nodemag.py`, `eq_nodemag_results.json` | Control: no demag, K1 = 6e4 → almost no grid dependence |
| `analyze.py`, `results_table.md`, `psw_layered_vs_uniform.png` | Table and figure |

For the detailed description see `docs/design/layered_z_demag.md` §3.3 in the worktree.

`seed_check.py`, `seed_check_log.txt`: confirm that the first 256 replicas of the fixed seeds (101/202) of test (v) reproduce the C++ test values exactly, and extend them to 1024. Combining all independent seeds, the residual at the same number of layers is P_sw ≤ ~0.03 (1.7σ at 8e11).
