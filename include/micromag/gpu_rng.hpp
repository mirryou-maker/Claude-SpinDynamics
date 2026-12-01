// gpu_rng.hpp — Task 2 multi-vendor Phase 0 (G0-4).
//
// Device-side counter-based RNG seam. The batched engine draws 3 standard
// normals per (replica,cell) per step from a Philox stream keyed by
// (seed, subsequence, offset). cuRAND and rocRAND expose the same device
// Philox API (curand_* <-> hiprand_*), so one body generates both arms; a SYCL
// backend swaps to oneMKL RNG. Under CUDA this is a 1:1 inline over cuRAND —
// bitwise identical to the pre-seam kernels.
//
// Requires MICROMAG_CUDA=1.
#pragma once

#ifdef MICROMAG_CUDA

#include "micromag/gpu_backend.hpp"   // backend-selection macros

#if defined(MICROMAG_GPU_BACKEND_CUDA)
#  include <curand_kernel.h>
#  define GPU_RNG_STATE   curandStatePhilox4_32_10_t
#  define GPU_RNG_INIT    curand_init
#  define GPU_RNG_NORMAL  curand_normal_double
#elif defined(MICROMAG_GPU_BACKEND_HIP)
#  include <hiprand/hiprand_kernel.h>
#  define GPU_RNG_STATE   hiprandStatePhilox4_32_10_t
#  define GPU_RNG_INIT    hiprand_init
#  define GPU_RNG_NORMAL  hiprand_normal_double
#endif

namespace micromag {
namespace gpu {

// Offset stride between consecutive steps of ONE Philox stream.
// curand_init's `offset` skips 32-bit outputs, while one draw of three
// normals (curand_normal_double x3) consumes 8 of them, so any stride < 8
// makes consecutive steps SHARE outputs. Measured (4.8M samples, lags 0-12):
//   stride 1 -> x-normal of step k+4 == z-normal of step k (|corr| = 1;
//               the v1.1.1 erratum of the batched engines); 2, 4 likewise;
//   stride 3, 6 -> no linear correlation, but the shared 32-bit words give
//               corr(z_k^2, x_{k+2}^2) = -0.059 (~120 sigma); stride 3 was
//               DepondtMertensGPU's offset before v1.1.1;
//   stride 8 -> disjoint outputs, all correlations at the noise floor.
// Every thermal kernel uses offset = step * kPhiloxStepStride.
constexpr unsigned long long kPhiloxStepStride = 8ull;

// Draw 3 N(0,1) samples from the counter-based stream identified by
// (seed, subsequence, offset). Same realisation for the same arguments →
// reusable across a predictor/corrector pair (Stratonovich).
__device__ inline void philox_normal3(unsigned seed,
                                      unsigned long long subsequence,
                                      unsigned long long offset,
                                      double& e0, double& e1, double& e2) {
#if defined(MICROMAG_GPU_BACKEND_CUDA) || defined(MICROMAG_GPU_BACKEND_HIP)
    GPU_RNG_STATE st;
    GPU_RNG_INIT((unsigned long long)seed, subsequence, offset, &st);
    e0 = GPU_RNG_NORMAL(&st);
    e1 = GPU_RNG_NORMAL(&st);
    e2 = GPU_RNG_NORMAL(&st);
#endif
}

}  // namespace gpu
}  // namespace micromag

#undef GPU_RNG_STATE
#undef GPU_RNG_INIT
#undef GPU_RNG_NORMAL

#endif // MICROMAG_CUDA
