# mumax3 DemagAccuracy torque check (SI L702–706, FINDINGS.md item 6) — archived 2026-12-30

`tq/` is copied unchanged from `ubuntu98:~/work/minimizer_bench/tq` (written 2026-12-09 09:14,
mumax3 3.11.1 linux, CUDA 12.9, RTX 3070 Ti). Each run is SP#4 (200×50×1, Ms = 800 kA/m,
A = 13 pJ/m) from `uniform(1, 0.1, 0)` with one `Minimize()`; `log.txt` holds mumax3's
own `maxtorque` (printed as `//MAXTORQUE_T`) and `m_final.ovf` the final state.

`eval_tq.py` (run 2026-12-30 on the local PC at commit 17e9310, float64 GPU module, field set of
`../../run_bench.py` `setup()` for sp4_S) evaluates the Claude-SD max|m×H| on each saved state.
It only evaluates the stored states; nothing was rerun. Output `eval_tq.json`:

| run | DemagAccuracy | mumax3 own maxtorque | CS-evaluated max|m×H| |
|---|---|---|---|
| `a.out` | not set (default 6) | 3.440e-6 T (2.74 A/m) | 122.7 A/m |
| `acc6` | 6 | 8.246e-6 T (6.56 A/m) | 123.7 A/m |
| `acc10` | 10 | 3.496e-6 T (2.78 A/m) | 94.2 A/m |
| `acc14` | 14 | 3.713e-6 T (2.95 A/m) | 73.2 A/m |

The benchmark run itself (`../eval.log`, sp4_S mx_minimize) gives 125 A/m.
