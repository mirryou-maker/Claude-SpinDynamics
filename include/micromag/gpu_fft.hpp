// gpu_fft.hpp — Task 2 multi-vendor Phase 0 (G0-3).
//
// Batched real<->complex FFT seam for the demag convolution. cuFFT and hipFFT
// (rocFFT) share a name-for-name API (cufft* <-> hipfft*), so one GpuFftManyRC
// body serves both arms; a SYCL backend swaps to oneMKL DFT (or VkFFT). The
// batched demag (batch=3R) is its first consumer. Under CUDA this is a 1:1
// inline over cuFFT — bitwise identical.
//
// Requires MICROMAG_CUDA=1.
#pragma once

#ifdef MICROMAG_CUDA

#include <stdexcept>
#include <string>

#include "micromag/gpu_backend.hpp"   // stream_t, backend macros

#if defined(MICROMAG_GPU_BACKEND_CUDA)
#  include <cufft.h>
#  define GPU_FFT_FN(name)  cufft##name       // cufft* <-> hipfft* are 1:1
#  define GPU_FFT_PFX(name) CUFFT_##name
#elif defined(MICROMAG_GPU_BACKEND_HIP)
#  include <hipfft/hipfft.h>
#  define GPU_FFT_FN(name)  hipfft##name
#  define GPU_FFT_PFX(name) HIPFFT_##name
#endif

namespace micromag {
namespace gpu {

using fft_complex_t = GPU_FFT_FN(DoubleComplex);
using fft_real_t    = double;

// Precision traits: double -> D2Z/Z2D, float -> R2C/C2R (cuFFT / hipFFT names
// are 1:1). Lets a consumer pick the transform precision from its storage
// type (e.g. GReal) without conditional compilation.
template <typename Real> struct FftPrec;
template <> struct FftPrec<double> {
    using complex_t = GPU_FFT_FN(DoubleComplex);
    static constexpr auto fwd_type = GPU_FFT_PFX(D2Z);
    static constexpr auto inv_type = GPU_FFT_PFX(Z2D);
    static auto exec_fwd(GPU_FFT_FN(Handle) p, double* in, complex_t* out) {
        return GPU_FFT_FN(ExecD2Z)(p, in, out);
    }
    static auto exec_inv(GPU_FFT_FN(Handle) p, complex_t* in, double* out) {
        return GPU_FFT_FN(ExecZ2D)(p, in, out);
    }
};
template <> struct FftPrec<float> {
    using complex_t = GPU_FFT_FN(Complex);
    static constexpr auto fwd_type = GPU_FFT_PFX(R2C);
    static constexpr auto inv_type = GPU_FFT_PFX(C2R);
    static auto exec_fwd(GPU_FFT_FN(Handle) p, float* in, complex_t* out) {
        return GPU_FFT_FN(ExecR2C)(p, in, out);
    }
    static auto exec_inv(GPU_FFT_FN(Handle) p, complex_t* in, float* out) {
        return GPU_FFT_FN(ExecC2R)(p, in, out);
    }
};

// Paired batched forward (real->complex) and inverse (complex->real) plans over
// `batch` contiguous transforms, in precision Real (double: D2Z/Z2D, float:
// R2C/C2R). idist/odist are per-transform strides (real_sz on the real side,
// cplx_sz on the complex side).
template <typename Real>
class GpuFftManyRCT {
public:
    using real_t    = Real;
    using complex_t = typename FftPrec<Real>::complex_t;

    // n: dims in FFT order {nz,ny,nx} (len rank). real_sz/cplx_sz per transform.
    GpuFftManyRCT(int rank, const int* n, int real_sz, int cplx_sz, int batch) {
        check(GPU_FFT_FN(PlanMany)(&fwd_, rank, const_cast<int*>(n), nullptr, 1, real_sz,
                                   nullptr, 1, cplx_sz, FftPrec<Real>::fwd_type, batch), "plan fwd");
        check(GPU_FFT_FN(PlanMany)(&inv_, rank, const_cast<int*>(n), nullptr, 1, cplx_sz,
                                   nullptr, 1, real_sz, FftPrec<Real>::inv_type, batch), "plan inv");
    }
    ~GpuFftManyRCT() {
        if (fwd_) GPU_FFT_FN(Destroy)(fwd_);
        if (inv_) GPU_FFT_FN(Destroy)(inv_);
    }
    GpuFftManyRCT(const GpuFftManyRCT&) = delete;
    GpuFftManyRCT& operator=(const GpuFftManyRCT&) = delete;

    void set_stream(stream_t s) {
        check(GPU_FFT_FN(SetStream)(fwd_, s), "setstream fwd");
        check(GPU_FFT_FN(SetStream)(inv_, s), "setstream inv");
    }
    void exec_fwd(real_t* in, complex_t* out) {
        check(FftPrec<Real>::exec_fwd(fwd_, in, out), "exec fwd");
    }
    void exec_inv(complex_t* in, real_t* out) {
        check(FftPrec<Real>::exec_inv(inv_, in, out), "exec inv");
    }

private:
    GPU_FFT_FN(Handle) fwd_ = 0, inv_ = 0;
    static void check(GPU_FFT_FN(Result) r, const char* what) {
        if (r != GPU_FFT_PFX(SUCCESS))
            throw std::runtime_error(std::string("GPU FFT error [") + what + "] " +
                                     std::to_string((int)r));
    }
};

// Double-precision pair (D2Z/Z2D) — the original seam type.
using GpuFftManyRC = GpuFftManyRCT<double>;

}  // namespace gpu
}  // namespace micromag

#endif // MICROMAG_CUDA
