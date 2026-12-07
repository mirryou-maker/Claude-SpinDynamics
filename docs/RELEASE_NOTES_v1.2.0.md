# Claude-SD v1.2.0 — release notes

## Performance: per-component demagnetization FFTs on large grids

`DemagFieldGPU` (cuFFT builds) transformed the three magnetization components
with one batch=3 cuFFT plan. On large grids the working set of that batched
transform (three complex component buffers) no longer fits in the GPU L2
cache, and the same cuFFT kernels ran 1.6–1.9× slower per component than
three separate per-component transforms (Nsight Systems profiles,
`benchmarks/fft_share/`).

`DemagFieldGPU` now selects the transform layout at construction:

- three per-component (batch=1) transforms when the three-component complex
  buffer exceeds half the device L2 (float32 builds) or the whole L2
  (float64 builds);
- the batch=3 plan otherwise (fewer launches; faster on small grids).

`MICROMAG_DEMAG_FFT_SPLIT=0/1` forces either path; `DemagFieldGPU.fft_split`
reports the choice. Both paths give the same field (bit-identical in the
A/B runs; new test `DemagFieldGPU: split and batched FFT paths agree`).

Measured RK4 step time, float32 cuFFT build, RTX 5060 Ti (32 MB L2),
A/B in one process (`benchmarks/fft_share/ab_fft_split_f32.json`):
1.09× faster at 0.26 M cells, 1.39× at 0.41 M, 1.32× at 0.54 M, 1.01× at
2.5 M; unchanged below 0.2 M cells. float64: within ±2 % (FFTs are
compute-bound in float64 on consumer GPUs). VkFFT builds are unchanged.

## Other changes since v1.1.1

- Batched kernels: the a_J prefactor variable is named for its value
  (γ₀ħ/(e M_s d)); the thermal σ uses `constants::` (bit-identical results).
- SP#4 documentation and demo apps compare with the published µMAG
  submissions (−0.9812 … −0.9863 at 1 ns) instead of a single
  untraceable reference value.

## Known limitation

`MinimizeGPU` in float32 builds stalls at a residual torque of tens to
hundreds of A/m: its energy-acceptance line search cannot resolve energy
changes below the float32 round-off of the total energy. The end state
agrees with `RelaxGPU`; use `RelaxGPU` or a float64 build when tight
convergence is required. The float32 test suite no longer requires
`MinimizeGPU` to converge within its step limit.
