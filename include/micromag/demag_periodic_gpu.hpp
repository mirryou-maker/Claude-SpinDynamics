#pragma once

// DemagFieldPeriodicGPU: cuFFT-based GPU periodic-BC demag.
// No zero-padding (8x smaller FFT than open-BC DemagFieldGPU).
// Kernel precomputed on CPU via periodic Newell image sum, then uploaded once.
// Same IEffectiveField interface — drop-in replacement for DemagFieldPeriodic.

#ifdef MICROMAG_CUDA

#include "demag_gpu_iface.hpp"
#include "effective_field.hpp"
#include "field.hpp"
#include "gpu_real.hpp"
#include "grid.hpp"
#include "material.hpp"
#include "types.hpp"

using cufftHandle = int;

namespace micromag {

class DemagFieldPeriodicGPU : public IEffectiveField, public IDemagGPU {
public:
    // n_rep: number of image-cell repetitions per dimension in Newell sum
    // (default 2 → 5^3 = 125 images, same as CPU DemagFieldPeriodic).
    explicit DemagFieldPeriodicGPU(const StructuredGrid& grid, int n_rep = 2);
    ~DemagFieldPeriodicGPU();

    DemagFieldPeriodicGPU(const DemagFieldPeriodicGPU&)            = delete;
    DemagFieldPeriodicGPU& operator=(const DemagFieldPeriodicGPU&) = delete;

    void accumulate(const VectorField3D& m, const Material& mat,
                    VectorField3D& H_out) const override;
    Real energy(const VectorField3D& m, const Material& mat) const override;
    ScalarField3D energy_density(const VectorField3D& m,
                                  const Material& mat) const override;
    const char* name() const override { return "DemagFieldPeriodicGPU"; }

    // G-path: add H_demag to d_H_out [3×N component-major, on-GPU].
    // d_m must already be on GPU; syncs before returning.
    void accumulate_gpu_ptr(const GReal* d_m, const Material& mat,
                             GReal* d_H_out) const override;

private:
    Index nx_, ny_, nz_;
    Real  dx_, dy_, dz_;
    Index fft_nx_;        // nx_/2 + 1

    size_t real_sz_;      // nx_ * ny_ * nz_
    size_t cplx_sz_;      // fft_nx_ * ny_ * nz_

    int n_rep_;
    double far_field_rho_;   // demag_far_field_rho() at construction

    // GPU buffers — component-major, 3 slices each (void* cast in .cu)
    void* d_M_all_  = nullptr;  // GReal[3 × real_sz_]  M upload; also reused as the inverse-FFT (H) output
    void* d_MF_all_ = nullptr;  // GREAL_CUFFT_COMPLEX[3 × cplx_sz_] FFT(M); pointwise MAC writes H_f in-place here

    // GPU kernel (frequency-domain, each 6 components)
    void* d_K_xx_ = nullptr;  // GREAL_CUFFT_COMPLEX[cplx_sz_]
    void* d_K_yy_ = nullptr;
    void* d_K_zz_ = nullptr;
    void* d_K_xy_ = nullptr;
    void* d_K_xz_ = nullptr;
    void* d_K_yz_ = nullptr;

    // Pinned host staging (GReal for P11 float32 compat)
    GReal* h_M_pinned_ = nullptr;   // GReal[3 × real_sz_]
    GReal* h_H_pinned_ = nullptr;   // GReal[3 × real_sz_]

    // cuFFT plans (type matches GREAL_CUFFT_TYPE / GREAL_CUFFT_ITYPE)
    cufftHandle plan_fwd_single_  = 0;  // single R2C or D2Z (kernel precompute)
    cufftHandle plan_fwd_batch_   = 0;  // batch=3 R2C or D2Z
    cufftHandle plan_inv_batch_   = 0;  // batch=3 C2R or Z2D

    // CUDA stream.
    // stream_owned_=true  → stream_ was created in constructor; destructor destroys it.
    // stream_owned_=false → stream_ is an external (integrator-owned) stream.
    void* stream_       = nullptr;
    bool  stream_owned_ = true;

    void precompute_kernel();

public:
    // P2: redirect batch FFT plans to an external (integrator-owned) stream.
    void set_stream(void* s) override;
};

}  // namespace micromag

#endif // MICROMAG_CUDA
