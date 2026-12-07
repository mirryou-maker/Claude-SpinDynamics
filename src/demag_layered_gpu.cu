// demag_layered_gpu.cu — LayeredDemagFieldGPU (non-uniform layer thickness).
// See include/micromag/demag_layered_gpu.hpp and docs/design/layered_z_demag.md.

#ifdef MICROMAG_CUDA

#include <cufft.h>
#include <cuda_runtime.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "micromag/cuda_sync_debug.hpp"
#include "micromag/demag_layered_gpu.hpp"
#include "micromag/gpu_real.hpp"

using micromag::GReal;

#define CUDA_CHECK(call)                                                \
    do {                                                                \
        cudaError_t _e = (call);                                        \
        if (_e != cudaSuccess)                                          \
            throw std::runtime_error(std::string("CUDA: ")              \
                                   + cudaGetErrorString(_e));           \
    } while (0)
#define CUFFT_CHECK(call)                                               \
    do {                                                                \
        cufftResult _r = (call);                                        \
        if (_r != CUFFT_SUCCESS)                                        \
            throw std::runtime_error("cuFFT error " +                  \
                                     std::to_string((int)_r));         \
    } while (0)

namespace {

using cplx = GREAL_CUFFT_COMPLEX;

// Replica-batched layout (R = 1 for LayeredDemagFieldGPU):
//   m, H : [R][3][N]            (m[r*3N + c*N + idx])
//   planes: [R][3][nz][rsz/csz]  (plane index (r*3 + c)*nz + k)

// M planes: r[((rep*3 + c)*nz + k)*rsz + j*px + i] = Ms * m[rep*3N + c*N + idx]
__global__ void lay_scatter(GReal* __restrict__ r, const GReal* __restrict__ m,
                            double Ms, int nx, int ny, int nz, int px,
                            size_t rsz, int N, int R) {
    const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= static_cast<long long>(R) * N) return;
    const int rep = static_cast<int>(t / N);
    const int idx = static_cast<int>(t - static_cast<long long>(rep) * N);
    const int i = idx % nx;
    const int rr = idx / nx;
    const int j = rr % ny;
    const int k = rr / ny;
    const size_t off = static_cast<size_t>(i) + static_cast<size_t>(px) * j;
    const size_t mb = static_cast<size_t>(rep) * 3 * N;
    for (int c = 0; c < 3; ++c)
        r[static_cast<size_t>((rep * 3 + c) * nz + k) * rsz + off] =
            static_cast<GReal>(Ms * static_cast<double>(m[mb + static_cast<size_t>(c) * N + idx]));
}

// H[rep*3N + c*N + idx] += norm * r[((rep*3 + c)*nz + k)*rsz + j*px + i]
__global__ void lay_gather_add(GReal* __restrict__ H, const GReal* __restrict__ r,
                               double norm, int nx, int ny, int nz, int px,
                               size_t rsz, int N, int R) {
    const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= static_cast<long long>(R) * N) return;
    const int rep = static_cast<int>(t / N);
    const int idx = static_cast<int>(t - static_cast<long long>(rep) * N);
    const int i = idx % nx;
    const int rr = idx / nx;
    const int j = rr % ny;
    const int k = rr / ny;
    const size_t off = static_cast<size_t>(i) + static_cast<size_t>(px) * j;
    const size_t mb = static_cast<size_t>(rep) * 3 * N;
    for (int c = 0; c < 3; ++c) {
        const size_t o = mb + static_cast<size_t>(c) * N + idx;
        H[o] = static_cast<GReal>(static_cast<double>(H[o]) +
               norm * static_cast<double>(r[static_cast<size_t>((rep * 3 + c) * nz + k) * rsz + off]));
    }
}

// Layer-pair MAC: thread per (rep, k, q); Hf_k(q) = -sum_l K^{kl}(q) Mf_l(q).
// Stored pairs k <= l; for k > l use reciprocity: K^{kl} = (t_l/t_k) K^{lk}
// with the (imaginary) xz, yz components negated. K is shared by all replicas.
__global__ void lay_mac(cplx* __restrict__ hf, const cplx* __restrict__ mf,
                        const GReal* __restrict__ K, const double* __restrict__ t,
                        int nz, size_t csz, int R) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t per_rep = csz * static_cast<size_t>(nz);
    if (gid >= per_rep * static_cast<size_t>(R)) return;
    const size_t rep = gid / per_rep;
    const size_t g = gid - rep * per_rep;
    const int k = static_cast<int>(g / csz);
    const size_t q = g % csz;
    const size_t pb = rep * 3 * per_rep;   // replica plane base (in elements)
    GReal hxr = 0, hxi = 0, hyr = 0, hyi = 0, hzr = 0, hzi = 0;
    for (int l = 0; l < nz; ++l) {
        size_t p; GReal f, so;
        if (k <= l) { p = static_cast<size_t>(k * nz - (k * (k - 1)) / 2 + (l - k)); f = 1; so = 1; }
        else        { p = static_cast<size_t>(l * nz - (l * (l - 1)) / 2 + (k - l));
                      f = static_cast<GReal>(t[l] / t[k]); so = -1; }
        const GReal* B = K + p * 6 * csz + q;
        const GReal kxx = f * B[0], kyy = f * B[csz], kzz = f * B[2 * csz], kxy = f * B[3 * csz];
        const GReal ixz = f * so * B[4 * csz], iyz = f * so * B[5 * csz];
        const cplx Mx = mf[pb + static_cast<size_t>(0 * nz + l) * csz + q];
        const cplx My = mf[pb + static_cast<size_t>(1 * nz + l) * csz + q];
        const cplx Mz = mf[pb + static_cast<size_t>(2 * nz + l) * csz + q];
        // i*a*(x + i y) = -a*y + i a*x
        hxr += kxx * Mx.x + kxy * My.x - ixz * Mz.y;
        hxi += kxx * Mx.y + kxy * My.y + ixz * Mz.x;
        hyr += kxy * Mx.x + kyy * My.x - iyz * Mz.y;
        hyi += kxy * Mx.y + kyy * My.y + iyz * Mz.x;
        hzr += -ixz * Mx.y - iyz * My.y + kzz * Mz.x;
        hzi +=  ixz * Mx.x + iyz * My.x + kzz * Mz.y;
    }
    cplx* Hx = hf + pb + static_cast<size_t>(0 * nz + k) * csz + q;
    cplx* Hy = hf + pb + static_cast<size_t>(1 * nz + k) * csz + q;
    cplx* Hz = hf + pb + static_cast<size_t>(2 * nz + k) * csz + q;
    Hx->x = -hxr; Hx->y = -hxi;
    Hy->x = -hyr; Hy->y = -hyi;
    Hz->x = -hzr; Hz->y = -hzi;
}

constexpr int TPB = 256;
inline unsigned nblk(size_t n) { return static_cast<unsigned>((n + TPB - 1) / TPB); }

}  // namespace

namespace micromag {

// ---------------------------------------------------------------------------
// LayeredDemagGPUEngine — kernel + buffers + batched plans for R replicas
// ---------------------------------------------------------------------------
LayeredDemagGPUEngine::LayeredDemagGPUEngine(const LayeredDemagKernel& K, int R) : R_(R) {
    if (R <= 0) throw std::invalid_argument("LayeredDemagGPUEngine: R must be > 0");
    nx_ = K.nx; ny_ = K.ny; nz_ = K.nz; px_ = K.px; py_ = K.py;
    N_ = static_cast<std::size_t>(nx_ * ny_ * nz_);
    rsz_ = static_cast<std::size_t>(px_ * py_);
    csz_ = K.csz;
    const std::size_t nb = static_cast<std::size_t>(3 * nz_) * static_cast<std::size_t>(R_);
    try {
        std::vector<GReal> hK(K.data.size());
        for (std::size_t i = 0; i < hK.size(); ++i) hK[i] = static_cast<GReal>(K.data[i]);
        CUDA_CHECK(cudaMalloc(&d_K_, hK.size() * sizeof(GReal)));
        CUDA_CHECK(cudaMemcpy(d_K_, hK.data(), hK.size() * sizeof(GReal), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_t_, K.t.size() * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_t_, K.t.data(), K.t.size() * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_r_,  nb * rsz_ * sizeof(GReal)));
        CUDA_CHECK(cudaMalloc(&d_mf_, nb * csz_ * sizeof(GREAL_CUFFT_COMPLEX)));
        CUDA_CHECK(cudaMalloc(&d_hf_, nb * csz_ * sizeof(GREAL_CUFFT_COMPLEX)));

        int n[2] = {static_cast<int>(py_), static_cast<int>(px_)};
        cufftHandle pf = 0, pi = 0;
        CUFFT_CHECK(cufftPlanMany(&pf, 2, n, nullptr, 1, static_cast<int>(rsz_),
                                  nullptr, 1, static_cast<int>(csz_),
                                  GREAL_CUFFT_TYPE, static_cast<int>(nb)));
        plan_fwd_ = pf; fwd_ok_ = true;
        CUFFT_CHECK(cufftPlanMany(&pi, 2, n, nullptr, 1, static_cast<int>(csz_),
                                  nullptr, 1, static_cast<int>(rsz_),
                                  GREAL_CUFFT_ITYPE, static_cast<int>(nb)));
        plan_inv_ = pi; inv_ok_ = true;
    } catch (...) {
        release_();
        throw;
    }
}

void LayeredDemagGPUEngine::release_() {
    if (fwd_ok_) cufftDestroy(plan_fwd_);
    if (inv_ok_) cufftDestroy(plan_inv_);
    fwd_ok_ = inv_ok_ = false;
    cudaFree(d_K_); cudaFree(d_t_); cudaFree(d_r_); cudaFree(d_mf_); cudaFree(d_hf_);
    d_K_ = d_t_ = d_r_ = d_mf_ = d_hf_ = nullptr;
}

LayeredDemagGPUEngine::~LayeredDemagGPUEngine() { release_(); }

void LayeredDemagGPUEngine::accumulate_add(const GReal* d_m, double Ms, GReal* d_H,
                                           void* stream) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!stream_bound_ || stream != bound_stream_) {
        CUFFT_CHECK(cufftSetStream(static_cast<cufftHandle>(plan_fwd_), s));
        CUFFT_CHECK(cufftSetStream(static_cast<cufftHandle>(plan_inv_), s));
        bound_stream_ = stream; stream_bound_ = true;
    }
    const std::size_t nb = static_cast<std::size_t>(3 * nz_) * static_cast<std::size_t>(R_);
    const int N = static_cast<int>(N_);
    const std::size_t RN = N_ * static_cast<std::size_t>(R_);

    CUDA_CHECK(cudaMemsetAsync(d_r_, 0, nb * rsz_ * sizeof(GReal), s));
    lay_scatter<<<nblk(RN), TPB, 0, s>>>(static_cast<GReal*>(d_r_), d_m, Ms,
                                          (int)nx_, (int)ny_, (int)nz_, (int)px_, rsz_, N, R_);
    MICROMAG_KERNEL_CHECK();
    CUFFT_CHECK(GREAL_CUFFT_EXEC_FWD(static_cast<cufftHandle>(plan_fwd_),
                                     static_cast<GREAL_CUFFT_REAL*>(d_r_),
                                     static_cast<GREAL_CUFFT_COMPLEX*>(d_mf_)));
    lay_mac<<<nblk(csz_ * static_cast<std::size_t>(nz_) * static_cast<std::size_t>(R_)), TPB, 0, s>>>(
        static_cast<cplx*>(d_hf_), static_cast<const cplx*>(d_mf_),
        static_cast<const GReal*>(d_K_), static_cast<const double*>(d_t_),
        (int)nz_, csz_, R_);
    MICROMAG_KERNEL_CHECK();
    CUFFT_CHECK(GREAL_CUFFT_EXEC_INV(static_cast<cufftHandle>(plan_inv_),
                                     static_cast<GREAL_CUFFT_COMPLEX*>(d_hf_),
                                     static_cast<GREAL_CUFFT_REAL*>(d_r_)));
    lay_gather_add<<<nblk(RN), TPB, 0, s>>>(d_H, static_cast<const GReal*>(d_r_),
                                             1.0 / static_cast<double>(rsz_),
                                             (int)nx_, (int)ny_, (int)nz_, (int)px_, rsz_, N, R_);
    MICROMAG_KERNEL_CHECK();
}

// ---------------------------------------------------------------------------
// LayeredDemagFieldGPU — single replica (R = 1) on its own / the caller's stream
// ---------------------------------------------------------------------------
LayeredDemagFieldGPU::LayeredDemagFieldGPU(const StructuredGrid& grid,
                                           const LayeredDemagOptions& opt) {
    const LayeredDemagKernel K = build_layered_demag_kernel(grid, opt);
    N_ = static_cast<std::size_t>(K.nx * K.ny * K.nz);
    eng_ = std::make_unique<LayeredDemagGPUEngine>(K, 1);
    try {
        CUDA_CHECK(cudaMalloc(&d_m_scratch_, 3 * N_ * sizeof(GReal)));
        CUDA_CHECK(cudaMalloc(&d_H_scratch_, 3 * N_ * sizeof(GReal)));
        cudaStream_t s;
        CUDA_CHECK(cudaStreamCreate(&s));
        stream_ = static_cast<void*>(s);
    } catch (...) {
        cudaFree(d_m_scratch_); cudaFree(d_H_scratch_);
        throw;
    }
}

LayeredDemagFieldGPU::~LayeredDemagFieldGPU() {
    cudaFree(d_m_scratch_); cudaFree(d_H_scratch_);
    if (stream_ && stream_owned_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
}

void LayeredDemagFieldGPU::set_stream(void* s) {
    if (s == stream_) return;
    if (stream_owned_ && stream_) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
        cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    }
    stream_ = s;
    stream_owned_ = false;
}

void LayeredDemagFieldGPU::accumulate_gpu_ptr(const GReal* d_m, const Material& mat,
                                              GReal* d_H_out) const {
    eng_->accumulate_add(d_m, mat.Ms, d_H_out, stream_);
    if (stream_owned_) CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)));
}

void LayeredDemagFieldGPU::accumulate(const VectorField3D& m, const Material& mat,
                                      VectorField3D& H_out) const {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    std::vector<GReal> h(3 * N_);
    for (std::size_t i = 0; i < N_; ++i) {
        const Vec3& v = m[static_cast<Index>(i)];
        h[i] = static_cast<GReal>(v.x);
        h[N_ + i] = static_cast<GReal>(v.y);
        h[2 * N_ + i] = static_cast<GReal>(v.z);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_m_scratch_, h.data(), 3 * N_ * sizeof(GReal),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemsetAsync(d_H_scratch_, 0, 3 * N_ * sizeof(GReal), s));
    accumulate_gpu_ptr(static_cast<const GReal*>(d_m_scratch_), mat,
                       static_cast<GReal*>(d_H_scratch_));
    CUDA_CHECK(cudaMemcpyAsync(h.data(), d_H_scratch_, 3 * N_ * sizeof(GReal),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (std::size_t i = 0; i < N_; ++i) {
        Vec3& o = H_out[static_cast<Index>(i)];
        o.x += h[i]; o.y += h[N_ + i]; o.z += h[2 * N_ + i];
    }
}

Real LayeredDemagFieldGPU::energy(const VectorField3D& m, const Material& mat) const {
    const StructuredGrid& g = m.grid();
    VectorField3D H(g);
    H.set_uniform({0, 0, 0});
    accumulate(m, mat, H);
    Real E = 0;
    for (Index i = 0; i < m.size(); ++i)
        E -= constants::mu_0 * mat.Ms * m[i].dot(H[i]) * g.cell_volume_at(i);
    return 0.5 * E;
}

ScalarField3D LayeredDemagFieldGPU::energy_density(const VectorField3D& m,
                                                   const Material& mat) const {
    const StructuredGrid& g = m.grid();
    VectorField3D H(g);
    H.set_uniform({0, 0, 0});
    accumulate(m, mat, H);
    ScalarField3D e(g);
    for (Index i = 0; i < m.size(); ++i)
        e[i] = -0.5 * constants::mu_0 * mat.Ms * m[i].dot(H[i]);
    return e;
}

}  // namespace micromag

#endif  // MICROMAG_CUDA
