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
// curand_init's `offset` skips 32-bit outputs, while one philox_normal3 call
// consumes 8 of them, so nearby offsets OVERLAP. Measured (4.8M samples,
// lags 0-12): stride 1 -> the x-normal of step k+4 equals the z-normal of
// step k (|corr| = 1; the v1.1.1 erratum in the batched engines), stride 2
// and 4 -> |corr| = 1 at lag 2 / lag 1, stride 3 and 8 -> |corr| <= 2e-3
// (noise floor). Stride 3 is what DepondtMertensGPU has always used
// (step_index*3), so the batched engines use it too.
// Callers pass offset = step * kPhiloxStepStride.
constexpr unsigned long long kPhiloxStepStride = 3ull;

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
