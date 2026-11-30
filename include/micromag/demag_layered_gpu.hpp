#pragma once

// LayeredDemagFieldGPU — GPU (cuFFT) implementation of the layered open-BC
// demag (non-uniform layer thickness along z; see demag_layered.hpp).
//
// The Fourier-space kernel is built once on the CPU by
// build_layered_demag_kernel() (same tensor code as the CPU LayeredDemagField,
// so CPU and GPU share one kernel definition) and uploaded as GReal.
// Per call: scatter Ms*m into 3*nz zero-padded 2-D planes, one batched 2-D
// R2C/D2Z cuFFT (batch 3*nz), one layer-pair MAC kernel, one batched C2R/Z2D,
// one gather-add into d_H_out. Works on uniform and layered grids;
// DemagFieldGPU delegates to it when the grid is layered.
//
// Requires MICROMAG_CUDA=1.

#ifdef MICROMAG_CUDA

#include <cstddef>
#include <memory>
#include <vector>

#include "demag_gpu_iface.hpp"
#include "demag_layered.hpp"
#include "effective_field.hpp"
#include "field.hpp"
#include "gpu_real.hpp"
#include "grid.hpp"
#include "material.hpp"
#include "types.hpp"

namespace micromag {

// Replica-batched layered demag engine: Fourier kernel (shared by all
// replicas), padded planes for R replicas, batched 2-D cuFFT (batch 3*nz*R).
// d_m / d_H layout [R][3][N] (m[r*3N + c*N + idx], the BatchedLLGGPU layout).
// Used with R = 1 by LayeredDemagFieldGPU and with R >= 1 by BatchedDemagGPU.
class LayeredDemagGPUEngine {
public:
    LayeredDemagGPUEngine(const LayeredDemagKernel& K, int R);
    ~LayeredDemagGPUEngine();
    LayeredDemagGPUEngine(const LayeredDemagGPUEngine&)            = delete;
    LayeredDemagGPUEngine& operator=(const LayeredDemagGPUEngine&) = delete;

    // H += H_demag(Ms*m) for all R replicas, enqueued on `stream` (no sync).
    void accumulate_add(const GReal* d_m, double Ms, GReal* d_H, void* stream);
    int R() const { return R_; }

private:
    void release_();
    int R_ = 1;
    Index nx_ = 0, ny_ = 0, nz_ = 0, px_ = 0, py_ = 0;
    std::size_t N_ = 0, rsz_ = 0, csz_ = 0;
    void* d_K_  = nullptr;   // GReal[n_pairs*6*csz]  Fourier kernel (real-valued storage)
    void* d_t_  = nullptr;   // double[nz]            layer thicknesses (reciprocity factor)
    void* d_r_  = nullptr;   // GReal[R*3*nz*rsz]     padded real planes (M in, H out)
    void* d_mf_ = nullptr;   // complex[R*3*nz*csz]   FFT(M)
    void* d_hf_ = nullptr;   // complex[R*3*nz*csz]   H_f
    int   plan_fwd_ = 0, plan_inv_ = 0;   // cufftHandle
    bool  fwd_ok_ = false, inv_ok_ = false;
    void* bound_stream_ = nullptr;
    bool  stream_bound_ = false;
};

class LayeredDemagFieldGPU : public IEffectiveField, public IDemagGPU {
public:
    explicit LayeredDemagFieldGPU(const StructuredGrid& grid,
                                  const LayeredDemagOptions& opt = {});
    ~LayeredDemagFieldGPU() override;

    LayeredDemagFieldGPU(const LayeredDemagFieldGPU&)            = delete;
    LayeredDemagFieldGPU& operator=(const LayeredDemagFieldGPU&) = delete;

    // IEffectiveField (host path: upload m, compute, download H, add).
    void accumulate(const VectorField3D& m, const Material& mat,
                    VectorField3D& H_out) const override;
    Real energy(const VectorField3D& m, const Material& mat) const override;
    ScalarField3D energy_density(const VectorField3D& m,
                                  const Material& mat) const override;
    const char* name() const override { return "LayeredDemagFieldGPU"; }

    // IDemagGPU: d_m, d_H_out are [3×N] component-major device arrays.
    // Standalone mode syncs before returning; after set_stream() no sync.
    void accumulate_gpu_ptr(const GReal* d_m, const Material& mat,
                            GReal* d_H_out) const override;
    void set_stream(void* s) override;

private:
    std::size_t N_ = 0;
    std::unique_ptr<LayeredDemagGPUEngine> eng_;   // R = 1
    void* d_m_scratch_ = nullptr;   // GReal[3N] host-path upload
    void* d_H_scratch_ = nullptr;   // GReal[3N] host-path result
    void* stream_       = nullptr;
    bool  stream_owned_ = true;
};

}  // namespace micromag

#endif  // MICROMAG_CUDA
