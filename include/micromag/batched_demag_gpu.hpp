// batched_demag_gpu.hpp — Task 2 Phase 2.2: replica-batched demag (cuFFT batch=R).
//
// The demag kernel tensor is identical across replicas (shared geometry), so it
// is precomputed ONCE; each step runs a batched forward FFT of M over all R
// replicas (batch = 3R), a pointwise tensor contraction that broadcasts the
// shared kernel, and a batched inverse FFT. Physics matches DemagField /
// DemagFieldGPU exactly (Newell tensor, H_demag = −N·M, 1/real_sz norm) — a
// single replica reproduces the reference field. See roadmap Task 2, Phase 2.2.
//
// Standalone/full-complex kernel form (not the production symmetry-compressed
// one): simpler and correct; kernel memory is O(6·cplx_sz), negligible for the
// small grids (10²–10³ cells) that finite-T replica batching targets.
//
// Layered grids (non-uniform layer thickness, StructuredGrid(nx,ny,dx,dy,{t_k})):
// the constructor switches to the replica-batched layered engine
// (LayeredDemagGPUEngine: in-plane 2-D cuFFT, batch 3*nz*R, layer-pair sum
// H_k = -sum_l K^{kl} M_l with the nz(nz+1)/2 stored pair tensors of
// build_layered_demag_kernel). force_layered = true selects that engine on a
// uniform grid too (diagnostics / equivalence tests).
//
// Both engines use the shared far-field kernel switch (demag_tensor.hpp).
//
// Requires MICROMAG_CUDA=1.
#pragma once

#ifdef MICROMAG_CUDA

#include "micromag/gpu_real.hpp"
#include "micromag/gpu_fft.hpp"   // G0-3 batched FFT seam
#include "micromag/grid.hpp"

#include <vector>

namespace micromag {

class LayeredDemagGPUEngine;

class BatchedDemagGPU {
public:
    // Precision of the per-step convolution follows GReal (as in DemagFieldGPU):
    // double build -> D2Z/Z2D on double buffers (unchanged), MICROMAG_FLOAT32
    // build -> R2C/C2R on float buffers. The Newell kernel is always built and
    // transformed in double (fft1_), then rounded to GReal once.
    using BatchFft = gpu::GpuFftManyRCT<GReal>;

    BatchedDemagGPU(const StructuredGrid& grid, int R, bool force_layered = false);
    ~BatchedDemagGPU();

    BatchedDemagGPU(const BatchedDemagGPU&) = delete;
    BatchedDemagGPU& operator=(const BatchedDemagGPU&) = delete;

    // H += H_demag(m) for all R replicas. d_m, d_H are [R·3N] component-major
    // within a replica (m[r·3N + c·N + idx]) — the BatchedLLGGPU layout. Runs on
    // `stream` (the integrator's stream) with no internal sync.
    void accumulate_add(const GReal* d_m, GReal* d_H, double Ms, void* stream);

    // Host convenience (tests / diagnostics): H_demag for all R replicas from a
    // host state m [R·3N] (same layout); returns H [R·3N] in A/m. Synchronous.
    std::vector<double> field_host(const std::vector<double>& m, double Ms);

    // Bind the batched cuFFT plans to an external stream (call once).
    void set_stream(void* stream);

    // True when the layered (per-layer thickness) engine is in use.
    bool is_layered() const { return layered_ != nullptr; }

private:
    int    R_, nx_, ny_, nz_;
    long   N_;
    int    pad_nx_, pad_ny_, pad_nz_, fft_nx_;
    size_t real_sz_, cplx_sz_;   // per replica-component
    double norm_;

    void precompute_kernel_(double dx, double dy, double dz);

    // device kernel (shared): 6 real components [cplx_sz_], GReal
    void* d_Kxx_ = nullptr; void* d_Kyy_ = nullptr; void* d_Kzz_ = nullptr;
    void* d_Kxy_ = nullptr; void* d_Kxz_ = nullptr; void* d_Kyz_ = nullptr;
    // batched scratch
    void* d_M_  = nullptr;   // GReal [R·3·real_sz]  (padded M; reused for inverse output)
    void* d_MF_ = nullptr;   // BatchFft::complex_t [R·3·cplx_sz]

    BatchFft*          fft_  = nullptr;   // batched fwd+inv in GReal precision, batch = 3R
    gpu::GpuFftManyRC* fft1_ = nullptr;   // double single-transform fwd, kernel precompute

    LayeredDemagGPUEngine* layered_ = nullptr;   // owned; non-null → layered engine
};

}  // namespace micromag

#endif // MICROMAG_CUDA
