// relax_gpu.cu — GPU energy minimisation (RelaxGPU + MinimizeGPU).
//
// All stepping and convergence checking stay on GPU.
// Only ONE scalar D2H per convergence check (max torque or energy).
//
// Memory layout: [3×N] component-major, x-fastest.

#ifdef MICROMAG_CUDA

#include <limits>
#include "micromag/gpu_stream_pool.hpp"
#include <cuda_runtime.h>
#include "micromag/cuda_sync_debug.hpp"
#include <cub/device/device_reduce.cuh>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstring>   // memcpy

#include "micromag/geom_mask.hpp"
#include "micromag/gpu_real.hpp"
#include "micromag/relax_gpu.hpp"
#include "micromag/relax_stability.hpp"
#include "micromag/types.hpp"

#define CUDA_CHECK(call)                                                \
    do {                                                                \
        cudaError_t _e = (call);                                        \
        if (_e != cudaSuccess)                                          \
            throw std::runtime_error(std::string("CUDA(relax): ")      \
                                   + cudaGetErrorString(_e));           \
    } while (0)

namespace micromag {

// ===========================================================================
// CUB DeviceReduce helpers — one robust, single-call GPU reduction over N
// elements (replaces the previous shared-memory block reductions, which also
// silently lost accuracy for N > 65536 in the two-pass energy sum). Temp
// storage is sized on first use and cached in (d_tmp, cap).
// ===========================================================================
static void cub_max(void*& d_tmp, size_t& cap,
                    const double* d_in, double* d_out, int N, cudaStream_t s) {
    size_t need = 0;
    CUDA_CHECK(cub::DeviceReduce::Max(nullptr, need, d_in, d_out, N, s));
    if (need > cap) {
        if (d_tmp) cudaFree(d_tmp);
        CUDA_CHECK(cudaMalloc(&d_tmp, need));
        cap = need;
    }
    size_t bytes = need;
    CUDA_CHECK(cub::DeviceReduce::Max(d_tmp, bytes, d_in, d_out, N, s));
}

static void cub_sum(void*& d_tmp, size_t& cap,
                    const double* d_in, double* d_out, int N, cudaStream_t s) {
    size_t need = 0;
    CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, need, d_in, d_out, N, s));
    if (need > cap) {
        if (d_tmp) cudaFree(d_tmp);
        CUDA_CHECK(cudaMalloc(&d_tmp, need));
        cap = need;
    }
    size_t bytes = need;
    CUDA_CHECK(cub::DeviceReduce::Sum(d_tmp, bytes, d_in, d_out, N, s));
}

// ===========================================================================
// Damping-only Euler step:
//   dm/dt = -γ'αμ₀ m×(m×H)   (no precession)
//   m_new = m + dt * dm/dt,   then normalise
// ===========================================================================
__global__ static void damping_euler_kernel(
    GReal* __restrict__ m,        // [3N] updated in-place
    const GReal* __restrict__ H,  // [3N] effective field
    int N, double gp_alpha, double dt)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const double mx = static_cast<double>(m[0*N+idx]),
                 my = static_cast<double>(m[1*N+idx]),
                 mz = static_cast<double>(m[2*N+idx]);
    const double Hx = static_cast<double>(H[0*N+idx]),
                 Hy = static_cast<double>(H[1*N+idx]),
                 Hz = static_cast<double>(H[2*N+idx]);

    // mxH = m × H
    const double mxHx = my*Hz - mz*Hy;
    const double mxHy = mz*Hx - mx*Hz;
    const double mxHz = mx*Hy - my*Hx;

    // m×(m×H)
    const double mxmxHx = my*mxHz - mz*mxHy;
    const double mxmxHy = mz*mxHx - mx*mxHz;
    const double mxmxHz = mx*mxHy - my*mxHx;

    // dm = -γ'αμ₀ m×(m×H) × dt
    double nx = mx - gp_alpha * mxmxHx * dt;
    double ny = my - gp_alpha * mxmxHy * dt;
    double nz = mz - gp_alpha * mxmxHz * dt;

    // Normalise
    const double inv_n = 1.0 / sqrt(nx*nx + ny*ny + nz*nz);
    m[0*N+idx] = static_cast<GReal>(nx * inv_n);
    m[1*N+idx] = static_cast<GReal>(ny * inv_n);
    m[2*N+idx] = static_cast<GReal>(nz * inv_n);
}

// ===========================================================================
// Per-cell squared torque  |m×H|²  → tsq_out[N]  (reduced by cub::DeviceReduce::Max)
// ===========================================================================
__global__ static void torque_sq_kernel(
    double* __restrict__       tsq_out,  // [N] stays double for precise reduction
    const GReal* __restrict__  m,
    const GReal* __restrict__  H,
    int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const double mx = static_cast<double>(m[0*N+idx]),
                 my = static_cast<double>(m[1*N+idx]),
                 mz = static_cast<double>(m[2*N+idx]);
    const double Hx = static_cast<double>(H[0*N+idx]),
                 Hy = static_cast<double>(H[1*N+idx]),
                 Hz = static_cast<double>(H[2*N+idx]);
    const double tx = my*Hz - mz*Hy;
    const double ty = mz*Hx - mx*Hz;
    const double tz = mx*Hy - my*Hx;
    tsq_out[idx] = tx*tx + ty*ty + tz*tz;
}

// ===========================================================================
// Per-cell energy: e[i] = -mu0/2 * Ms * m[i]·H[i] * dV  (exchange + demag)
// We store just m·H (energy density / (mu0*Ms*dV/2))
// For total energy, the caller sums and scales.
// Actually, let's store m·H (dimensionless dot product), and scale later.
// ===========================================================================
__global__ static void mdot_vec_kernel(
    double* __restrict__       e_out,  // [N] (w_i) m.v per cell
    const GReal* __restrict__  m,
    double vx, double vy, double vz,
    const double* __restrict__ Ms_w,
    int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    double v = static_cast<double>(m[0*N+idx])*vx + static_cast<double>(m[1*N+idx])*vy
             + static_cast<double>(m[2*N+idx])*vz;
    if (Ms_w) v *= Ms_w[idx];
    e_out[idx] = v;
}

__global__ static void mdot_H_kernel(
    double* __restrict__       e_out,  // [N] (w_i) m.H per cell - double for reduction
    const GReal* __restrict__  m,
    const GReal* __restrict__  H,
    const double* __restrict__ Ms_w,   // optional per-cell Ms weight (null = 1)
    int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    double v = static_cast<double>(m[0*N+idx])*static_cast<double>(H[0*N+idx])
             + static_cast<double>(m[1*N+idx])*static_cast<double>(H[1*N+idx])
             + static_cast<double>(m[2*N+idx])*static_cast<double>(H[2*N+idx]);
    if (Ms_w) v *= Ms_w[idx];
    e_out[idx] = v;
}

// ===========================================================================
// copy [3N] GPU buffer → another (for trial step in minimize)
// ===========================================================================
__global__ static void copy3N_kernel(GReal* dst, const GReal* src, int N3) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N3) dst[i] = src[i];
}

// ===========================================================================
// Shared allocation helper
// ===========================================================================
static void relax_alloc(size_t N, GReal*& d_m, GReal*& d_H,
                         double*& d_max, void*& stream,
                         GReal** d_trial = nullptr,
                         double** d_energy = nullptr) {
    CUDA_CHECK(cudaMalloc(&d_m,    3 * N * sizeof(GReal)));
    CUDA_CHECK(cudaMalloc(&d_H,    3 * N * sizeof(GReal)));
    CUDA_CHECK(cudaMalloc(&d_max, sizeof(double)));
    if (d_trial)  CUDA_CHECK(cudaMalloc(d_trial, 3 * N * sizeof(GReal)));
    if (d_energy) CUDA_CHECK(cudaMalloc(d_energy, N * sizeof(double)));
    stream = acquire_solver_stream();
}

static void relax_free(GReal* d_m, GReal* d_H, double* d_max, void* stream, GReal* d_trial = nullptr, double* d_energy = nullptr) {
    cudaFree(d_m); cudaFree(d_H); cudaFree(d_max);
    if (d_trial)  cudaFree(d_trial);
    if (d_energy) cudaFree(d_energy);
    release_solver_stream(stream);   // pooled (gpu_stream_pool.hpp)
}

static void pack3N(const VectorField3D& m, size_t N, std::vector<GReal>& buf) {
    buf.resize(3 * N);
    for (Index i = 0; i < static_cast<Index>(N); ++i) {
        buf[i]       = static_cast<GReal>(m[i].x);
        buf[N   + i] = static_cast<GReal>(m[i].y);
        buf[2*N + i] = static_cast<GReal>(m[i].z);
    }
}

static void unpack3N(const std::vector<GReal>& buf, size_t N, VectorField3D& m) {
    for (Index i = 0; i < static_cast<Index>(N); ++i) {
        m[i].x = static_cast<double>(buf[i]);
        m[i].y = static_cast<double>(buf[N + i]);
        m[i].z = static_cast<double>(buf[2*N + i]);
    }
}

// ===========================================================================
// RelaxGPU
// ===========================================================================
RelaxGPU::RelaxGPU(const StructuredGrid& grid)
    : grid_(&grid), N_(static_cast<size_t>(grid.size())) {
    // d_percell_ ([N] torque² scratch) allocated via the d_energy slot.
    relax_alloc(N_, d_m_, d_H_, d_max_, stream_, nullptr, &d_percell_);
}

RelaxGPU::~RelaxGPU() {
    relax_free(d_m_, d_H_, d_max_, stream_, nullptr, d_percell_);
    if (d_cub_tmp_) cudaFree(d_cub_tmp_);
}

// Per-cell |m×H|² → CUB Max → sqrt. d_H_ must already hold H_eff for d_m_src.
double RelaxGPU::reduce_max_torque(const GReal* d_m_src) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    const int N = static_cast<int>(N_);
    const int blk = 256, grd = (N + blk - 1) / blk;
    torque_sq_kernel<<<grd, blk, 0, s>>>(d_percell_, d_m_src, d_H_, N);
    MICROMAG_KERNEL_CHECK();
    cub_max(d_cub_tmp_, cub_bytes_, d_percell_, d_max_, N, s);
    double h_max;
    CUDA_CHECK(cudaMemcpyAsync(&h_max, d_max_, sizeof(double), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return std::sqrt(h_max);
}

void RelaxGPU::upload(const VectorField3D& m) {
    std::vector<GReal> buf;
    pack3N(m, N_, buf);
    CUDA_CHECK(cudaMemcpy(d_m_, buf.data(), 3*N_*sizeof(GReal), cudaMemcpyHostToDevice));
}

void RelaxGPU::download(VectorField3D& m) const {
    std::vector<GReal> buf(3 * N_);
    CUDA_CHECK(cudaMemcpy(buf.data(), d_m_, 3*N_*sizeof(GReal), cudaMemcpyDeviceToHost));
    unpack3N(buf, N_, m);
}

void RelaxGPU::compute_H_eff(const Material& mat,
                               IDemagGPU& demag,
                               ExchangeFieldGPU& exch,
                               ZeemanFieldGPU& zeeman,
                               UniaxialAnisotropyFieldGPU* aniso) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    // Single-stream: redirect all fields to RelaxGPU's own stream so stream
    // ordering serialises the memset and every field kernel without barriers.
    demag.set_stream(stream_);
    exch.set_stream(stream_);
    zeeman.set_stream(stream_);
    if (aniso) aniso->set_stream(stream_);
    CUDA_CHECK(cudaMemsetAsync(d_H_, 0, 3*N_*sizeof(GReal), s));
    demag.accumulate_gpu_ptr(d_m_, mat, d_H_);
    exch.accumulate_gpu_ptr(d_m_, mat, d_H_);
    zeeman.accumulate_gpu_ptr(d_m_, mat, d_H_);
    if (aniso)
        aniso->accumulate_gpu_ptr(d_m_, mat, d_H_);
}

double RelaxGPU::max_torque_now(const Material& mat,
                                 IDemagGPU& demag,
                                 ExchangeFieldGPU& exch,
                                 ZeemanFieldGPU& zeeman,
                                 UniaxialAnisotropyFieldGPU* aniso) {
    compute_H_eff(mat, demag, exch, zeeman, aniso);
    return reduce_max_torque(d_m_);
}

int RelaxGPU::run(const Material& mat,
                   IDemagGPU& demag,
                   ExchangeFieldGPU& exch,
                   ZeemanFieldGPU& zeeman,
                   UniaxialAnisotropyFieldGPU* aniso,
                   Options opts) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    const int N = static_cast<int>(N_);
    const int blk = 256, grd = (N + blk - 1) / blk;

    const double gp_alpha = constants::gamma_0 * constants::mu_0 * opts.alpha_relax
                            / (1.0 + opts.alpha_relax * opts.alpha_relax);
    const double dt = opts.limit_dt
        ? std::min(static_cast<double>(opts.dt), relax_stable_dt(*grid_, mat, opts.alpha_relax))
        : static_cast<double>(opts.dt);
    last_dt_ = dt;
    converged_ = false;
    stalled_ = false;
    last_torque_ = -1.0;
    double best_tq = std::numeric_limits<double>::infinity();
    int no_improve = 0;

    for (int step = 0; step < opts.max_steps; ++step) {
        // Always recompute H_eff (required for correct physics every step).
        compute_H_eff(mat, demag, exch, zeeman, aniso);

        // Convergence check: D2H only one scalar every check_every steps.
        if (step % opts.check_every == 0) {
            const double tq = reduce_max_torque(d_m_);
            last_torque_ = tq;
            if (tq < opts.threshold) {
                converged_ = true;
                return step;
            }
            if (tq < best_tq) {
                best_tq = tq;
                no_improve = 0;
            } else if (opts.stall_checks > 0
                       && tq < opts.stall_gate * opts.threshold
                       && ++no_improve >= opts.stall_checks) {
                stalled_ = true;
                return step;
            }
        }

        // Damping-only Euler step
        damping_euler_kernel<<<grd, blk, 0, s>>>(
            d_m_,
            d_H_,
            N, gp_alpha, dt);
        MICROMAG_KERNEL_CHECK();
    }

    CUDA_CHECK(cudaStreamSynchronize(s));

    if (opts.throw_on_max)
        throw std::runtime_error(
            "RelaxGPU::run(): max_steps reached without convergence");
    return opts.max_steps;
}

// ===========================================================================
// MinimizeGPU
// ===========================================================================
MinimizeGPU::MinimizeGPU(const StructuredGrid& grid)
    : grid_(&grid), N_(static_cast<size_t>(grid.size())) {
    relax_alloc(N_, d_m_, d_H_, d_max_, stream_, &d_m_trial_, &d_energy_);
    if (!grid.is_uniform_z()) {
        // Layered grid: the line-search energy sum must weight each cell by its
        // volume; store V_i/V_ref (V_ref = layer-0 cell volume) as the weight.
        vol_w_.resize(N_);
        const Index nxy = grid.nx() * grid.ny();
        for (size_t i = 0; i < N_; ++i)
            vol_w_[i] = grid.dz(static_cast<Index>(i) / nxy) / grid.dz(0);
        CUDA_CHECK(cudaMalloc(&d_Ms_w_, N_ * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_Ms_w_, vol_w_.data(), N_ * sizeof(double),
                              cudaMemcpyHostToDevice));
    }
}

MinimizeGPU::~MinimizeGPU() {
    relax_free(d_m_, d_H_, d_max_, stream_, d_m_trial_, d_energy_);
    if (d_cub_tmp_) cudaFree(d_cub_tmp_);
    if (d_Ms_w_)    cudaFree(d_Ms_w_);
}

void MinimizeGPU::set_Ms_field(const ScalarField3D& Ms) {
    if (!d_Ms_w_)
        CUDA_CHECK(cudaMalloc(&d_Ms_w_, N_ * sizeof(double)));
    std::vector<double> h(N_);
    for (size_t i = 0; i < N_; ++i)
        h[i] = vol_w_.empty() ? static_cast<double>(Ms[static_cast<Index>(i)])
                              : static_cast<double>(Ms[static_cast<Index>(i)]) * vol_w_[i];
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    CUDA_CHECK(cudaMemcpyAsync(d_Ms_w_, h.data(), N_ * sizeof(double),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    ms_weighted_ = true;
}

void MinimizeGPU::clear_Ms_field() {
    ms_weighted_ = false;
    if (!vol_w_.empty()) {   // layered: revert to pure volume weights
        CUDA_CHECK(cudaMemcpy(d_Ms_w_, vol_w_.data(), N_ * sizeof(double),
                              cudaMemcpyHostToDevice));
        return;
    }
    if (d_Ms_w_) { cudaFree(d_Ms_w_); d_Ms_w_ = nullptr; }
}

// Per-cell |m×H|² → CUB Max → sqrt. d_H_ must already hold H_eff for d_m_src.
double MinimizeGPU::reduce_max_torque(const GReal* d_m_src) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    const int N = static_cast<int>(N_);
    const int blk = 256, grd = (N + blk - 1) / blk;
    torque_sq_kernel<<<grd, blk, 0, s>>>(d_energy_, d_m_src, d_H_, N);
    MICROMAG_KERNEL_CHECK();
    cub_max(d_cub_tmp_, cub_bytes_, d_energy_, d_max_, N, s);
    double h_max;
    CUDA_CHECK(cudaMemcpyAsync(&h_max, d_max_, sizeof(double), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return std::sqrt(h_max);
}

// Per-cell m·H → CUB Sum (one scalar). d_H_ must already hold H_eff for d_m_src.
double MinimizeGPU::reduce_mdotH_sum(const GReal* d_m_src) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    const int N = static_cast<int>(N_);
    const int blk = 256, grd = (N + blk - 1) / blk;
    mdot_H_kernel<<<grd, blk, 0, s>>>(d_energy_, d_m_src, d_H_, d_Ms_w_, N);
    MICROMAG_KERNEL_CHECK();
    cub_sum(d_cub_tmp_, cub_bytes_, d_energy_, d_max_, N, s);
    double h_sum;
    CUDA_CHECK(cudaMemcpyAsync(&h_sum, d_max_, sizeof(double), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return h_sum;
}

double MinimizeGPU::reduce_mdotV_sum(const GReal* d_m_src, const Vec3& v) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    const int N = static_cast<int>(N_);
    const int blk = 256, grd = (N + blk - 1) / blk;
    mdot_vec_kernel<<<grd, blk, 0, s>>>(d_energy_, d_m_src, (double)v.x, (double)v.y,
                                        (double)v.z, d_Ms_w_, N);
    MICROMAG_KERNEL_CHECK();
    cub_sum(d_cub_tmp_, cub_bytes_, d_energy_, d_max_, N, s);
    double h_sum;
    CUDA_CHECK(cudaMemcpyAsync(&h_sum, d_max_, sizeof(double), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return h_sum;
}

double MinimizeGPU::line_score(const GReal* d_m_src, const Vec3& H_zee) {
    double sc = reduce_mdotH_sum(d_m_src);
    if (H_zee.x != 0 || H_zee.y != 0 || H_zee.z != 0)
        sc += reduce_mdotV_sum(d_m_src, H_zee);
    return sc;
}

// Sum of uniform H_ext over the ZeemanFieldGPU members of a FieldSumGPU.
static Vec3 zeeman_sum(const FieldSumGPU& fs) {
    Vec3 h{0, 0, 0};
    for (auto* f : fs.fields())
        if (auto* z = dynamic_cast<const ZeemanFieldGPU*>(f)) h = h + z->H_ext();
    return h;
}

void MinimizeGPU::upload(const VectorField3D& m) {
    std::vector<GReal> buf;
    pack3N(m, N_, buf);
    CUDA_CHECK(cudaMemcpy(d_m_, buf.data(), 3*N_*sizeof(GReal), cudaMemcpyHostToDevice));
}

void MinimizeGPU::download(VectorField3D& m) const {
    std::vector<GReal> buf(3 * N_);
    CUDA_CHECK(cudaMemcpy(buf.data(), d_m_, 3*N_*sizeof(GReal), cudaMemcpyDeviceToHost));
    unpack3N(buf, N_, m);
}

void MinimizeGPU::compute_H_eff_for(GReal* d_m_src,
                                     const Material& mat,
                                     IDemagGPU& demag,
                                     ExchangeFieldGPU& exch,
                                     ZeemanFieldGPU& zeeman,
                                     UniaxialAnisotropyFieldGPU* aniso) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    demag.set_stream(stream_);
    exch.set_stream(stream_);
    zeeman.set_stream(stream_);
    if (aniso) aniso->set_stream(stream_);
    CUDA_CHECK(cudaMemsetAsync(d_H_, 0, 3*N_*sizeof(GReal), s));
    demag.accumulate_gpu_ptr(d_m_src, mat, d_H_);
    exch.accumulate_gpu_ptr(d_m_src, mat, d_H_);
    zeeman.accumulate_gpu_ptr(d_m_src, mat, d_H_);
    if (aniso)
        aniso->accumulate_gpu_ptr(d_m_src, mat, d_H_);
}

double MinimizeGPU::compute_energy(const Material& mat,
                                    IDemagGPU& demag,
                                    ExchangeFieldGPU& exch,
                                    ZeemanFieldGPU& zeeman,
                                    UniaxialAnisotropyFieldGPU* aniso) {
    // H_eff for current d_m_
    compute_H_eff_for(d_m_, mat, demag, exch, zeeman, aniso);

    // Per-cell m·H (+ Zeeman counted twice: its energy has no factor 1/2)
    const double h_sum = line_score(d_m_, zeeman.H_ext());

    // E = -mu0/2 * sum(Ms_i m.H) * dV. With no per-cell Ms field the
    // reduction is unweighted and the uniform mat.Ms multiplies here.
    // Layered grid: weights carry V_i/V_ref, so dV is the layer-0 volume.
    const double dV = vol_w_.empty() ? grid_->cell_volume() : grid_->cell_volume_layer(0);
    const double Ms_fac = ms_weighted_ ? 1.0 : mat.Ms;
    return -constants::mu_0 * 0.5 * Ms_fac * h_sum * dV;
}

int MinimizeGPU::run(const Material& mat,
                      IDemagGPU& demag,
                      ExchangeFieldGPU& exch,
                      ZeemanFieldGPU& zeeman,
                      UniaxialAnisotropyFieldGPU* aniso,
                      Options opts) {
    const Vec3 H_zee = zeeman.H_ext();
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    const int N = static_cast<int>(N_);
    const int blk = 256, grd = (N + blk - 1) / blk;

    const double alpha = 1.0;
    const double gp_alpha = constants::gamma_0 * constants::mu_0 * alpha / 2.0;
    double dt = opts.dt_init;

    for (int step = 0; step < opts.max_steps; ++step) {
        // H_eff for current m
        compute_H_eff_for(d_m_, mat, demag, exch, zeeman, aniso);

        // Convergence check every check_every steps
        if (step % opts.check_every == 0) {
            if (reduce_max_torque(d_m_) < opts.threshold)
                return step;
        }

        // Energy before trial step
        // Line-search score (higher = lower energy; see line_score()).
        const double S0 = line_score(d_m_, H_zee);

        // Trial step: copy m → m_trial, advance m_trial
        copy3N_kernel<<<(3*N+blk-1)/blk, blk, 0, s>>>(
            d_m_trial_,
            d_m_,
            3*N);
        MICROMAG_KERNEL_CHECK();
        damping_euler_kernel<<<grd, blk, 0, s>>>(
            d_m_trial_,
            d_H_,
            N, gp_alpha, dt);
        MICROMAG_KERNEL_CHECK();

        // Energy after trial (need H_eff for m_trial)
        compute_H_eff_for(d_m_trial_, mat, demag, exch, zeeman, aniso);
        const double S1 = line_score(d_m_trial_, H_zee);

        if (S1 > S0) {   // energy decreased
            // Accept: swap m ↔ m_trial
            std::swap(d_m_, d_m_trial_);
            dt = std::min(opts.dt_max, dt * 1.2);
        } else {
            dt *= 0.5;
            if (dt < opts.dt_min) {
                std::swap(d_m_, d_m_trial_);
                dt = opts.dt_init;
            }
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(s));

    if (opts.throw_on_max)
        throw std::runtime_error(
            "MinimizeGPU::run(): max_steps reached without convergence");
    return opts.max_steps;
}

// ===========================================================================
// RelaxGPU — FieldSumGPU overloads
// ===========================================================================
void RelaxGPU::compute_H_eff(const Material& mat, IDemagGPU& demag,
                               FieldSumGPU& extra_fields) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    demag.set_stream(stream_);
    extra_fields.set_stream(stream_);
    CUDA_CHECK(cudaMemsetAsync(d_H_, 0, 3*N_*sizeof(GReal), s));
    extra_fields.accumulate_gpu_ptr(d_m_, mat, d_H_);
    demag.accumulate_gpu_ptr(d_m_, mat, d_H_);
}

double RelaxGPU::max_torque_now(const Material& mat, IDemagGPU& demag,
                                 FieldSumGPU& extra_fields) {
    compute_H_eff(mat, demag, extra_fields);
    return reduce_max_torque(d_m_);
}

int RelaxGPU::run(const Material& mat, IDemagGPU& demag,
                   FieldSumGPU& extra_fields, Options opts) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    const int N = static_cast<int>(N_);
    const int blk = 256, grd = (N + blk - 1) / blk;

    const double gp_alpha = constants::gamma_0 * constants::mu_0 * opts.alpha_relax
                            / (1.0 + opts.alpha_relax * opts.alpha_relax);
    const double dt = opts.limit_dt
        ? std::min(static_cast<double>(opts.dt), relax_stable_dt(*grid_, mat, opts.alpha_relax))
        : static_cast<double>(opts.dt);
    last_dt_ = dt;
    converged_ = false;
    stalled_ = false;
    last_torque_ = -1.0;
    double best_tq = std::numeric_limits<double>::infinity();
    int no_improve = 0;

    for (int step = 0; step < opts.max_steps; ++step) {
        compute_H_eff(mat, demag, extra_fields);

        if (step % opts.check_every == 0) {
            const double tq = reduce_max_torque(d_m_);
            last_torque_ = tq;
            if (tq < opts.threshold) {
                converged_ = true;
                return step;
            }
            if (tq < best_tq) {
                best_tq = tq;
                no_improve = 0;
            } else if (opts.stall_checks > 0
                       && tq < opts.stall_gate * opts.threshold
                       && ++no_improve >= opts.stall_checks) {
                stalled_ = true;
                return step;
            }
        }

        damping_euler_kernel<<<grd, blk, 0, s>>>(
            d_m_,
            d_H_,
            N, gp_alpha, dt);
        MICROMAG_KERNEL_CHECK();
    }

    CUDA_CHECK(cudaStreamSynchronize(s));

    if (opts.throw_on_max)
        throw std::runtime_error(
            "RelaxGPU::run(): max_steps reached without convergence");
    return opts.max_steps;
}

// ===========================================================================
// MinimizeGPU — FieldSumGPU overloads
// ===========================================================================
void MinimizeGPU::compute_H_eff_for(GReal* d_m_src, const Material& mat,
                                     IDemagGPU& demag, FieldSumGPU& extra_fields) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    demag.set_stream(stream_);
    extra_fields.set_stream(stream_);
    CUDA_CHECK(cudaMemsetAsync(d_H_, 0, 3*N_*sizeof(GReal), s));
    extra_fields.accumulate_gpu_ptr(d_m_src, mat, d_H_);
    demag.accumulate_gpu_ptr(d_m_src, mat, d_H_);
}

double MinimizeGPU::compute_energy(const Material& mat, IDemagGPU& demag,
                                    FieldSumGPU& extra_fields) {
    compute_H_eff_for(d_m_, mat, demag, extra_fields);
    const double h_sum = line_score(d_m_, zeeman_sum(extra_fields));

    // E = -mu0/2 * sum(Ms_i m.H) * dV. With no per-cell Ms field the
    // reduction is unweighted and the uniform mat.Ms multiplies here.
    // Layered grid: weights carry V_i/V_ref, so dV is the layer-0 volume.
    const double dV = vol_w_.empty() ? grid_->cell_volume() : grid_->cell_volume_layer(0);
    const double Ms_fac = ms_weighted_ ? 1.0 : mat.Ms;
    return -constants::mu_0 * 0.5 * Ms_fac * h_sum * dV;
}

int MinimizeGPU::run(const Material& mat, IDemagGPU& demag,
                      FieldSumGPU& extra_fields, Options opts) {
    const Vec3 H_zee = zeeman_sum(extra_fields);
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    const int N = static_cast<int>(N_);
    const int blk = 256, grd = (N + blk - 1) / blk;

    const double alpha = 1.0;
    const double gp_alpha = constants::gamma_0 * constants::mu_0 * alpha / 2.0;
    double dt = opts.dt_init;

    for (int step = 0; step < opts.max_steps; ++step) {
        compute_H_eff_for(d_m_, mat, demag, extra_fields);

        if (step % opts.check_every == 0) {
            if (reduce_max_torque(d_m_) < opts.threshold)
                return step;
        }

        // Line-search score (higher = lower energy; see line_score()).
        const double S0 = line_score(d_m_, H_zee);

        copy3N_kernel<<<(3*N+blk-1)/blk, blk, 0, s>>>(
            d_m_trial_,
            d_m_,
            3*N);
        MICROMAG_KERNEL_CHECK();
        damping_euler_kernel<<<grd, blk, 0, s>>>(
            d_m_trial_,
            d_H_,
            N, gp_alpha, dt);
        MICROMAG_KERNEL_CHECK();

        compute_H_eff_for(d_m_trial_, mat, demag, extra_fields);
        const double S1 = line_score(d_m_trial_, H_zee);

        if (S1 > S0) {   // energy decreased
            std::swap(d_m_, d_m_trial_);
            dt = std::min(opts.dt_max, dt * 1.2);
        } else {
            dt *= 0.5;
            if (dt < opts.dt_min) {
                std::swap(d_m_, d_m_trial_);
                dt = opts.dt_init;
            }
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(s));

    if (opts.throw_on_max)
        throw std::runtime_error(
            "MinimizeGPU::run(): max_steps reached without convergence");
    return opts.max_steps;
}

// ===========================================================================
// MinimizeBBGPU — Barzilai–Borwein steepest descent (mumax3 Minimize())
// ===========================================================================
namespace {

constexpr int kBBBlock     = 256;
constexpr int kBBMaxBlocks = 1024;
constexpr int kBBNRed      = 5;   // dm·dm, dm·dk, dk·dk, max|dm|², max|m×H|²

// Cayley update + normalise: m = ((4-h²|k0|²) m0 + 4 h k0)/(4+h²|k0|²), |m|=1.
// Inactive cells and zero vectors (outside a geometry) keep m0.
__global__ void bb_cayley_kernel(GReal* __restrict__ m,
                                 const GReal* __restrict__ m0,
                                 const GReal* __restrict__ k0,
                                 const unsigned char* __restrict__ active,
                                 double h, int N)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double ax = static_cast<double>(m0[i]),
                 ay = static_cast<double>(m0[N + i]),
                 az = static_cast<double>(m0[2 * N + i]);
    if (active && !active[i]) {
        m[i] = m0[i]; m[N + i] = m0[N + i]; m[2 * N + i] = m0[2 * N + i];
        return;
    }
    const double tx = static_cast<double>(k0[i]),
                 ty = static_cast<double>(k0[N + i]),
                 tz = static_cast<double>(k0[2 * N + i]);
    const double t2  = h * h * (tx * tx + ty * ty + tz * tz);
    const double inv = 1.0 / (4.0 + t2);
    double rx = ((4.0 - t2) * ax + 4.0 * h * tx) * inv;
    double ry = ((4.0 - t2) * ay + 4.0 * h * ty) * inv;
    double rz = ((4.0 - t2) * az + 4.0 * h * tz) * inv;
    const double n = sqrt(rx * rx + ry * ry + rz * rz);
    if (n > 1e-30) { rx /= n; ry /= n; rz /= n; }
    m[i] = static_cast<GReal>(rx);
    m[N + i] = static_cast<GReal>(ry);
    m[2 * N + i] = static_cast<GReal>(rz);
}

// Fused: k = -m×(m×H) → k_out (0 for inactive cells), and per-block partial
// reductions (double) of dm·dm, dm·dk, dk·dk, max|dm|², max|m×H|² with
// dm = m - m0, dk = k0 - k (mumax3 sign). m0/k0 null → dm = dk = 0.
__global__ void bb_torque_reduce_kernel(const GReal* __restrict__ m,
                                        const GReal* __restrict__ H,
                                        GReal* __restrict__ k_out,
                                        const GReal* __restrict__ m0,
                                        const GReal* __restrict__ k0,
                                        const unsigned char* __restrict__ active,
                                        double* __restrict__ part, int N)
{
    __shared__ double s[kBBNRed][kBBBlock];
    double a_dmdm = 0, a_dmdk = 0, a_dkdk = 0, a_dm2 = 0, a_tq2 = 0;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
        if (active && !active[i]) {
            k_out[i] = GReal(0); k_out[N + i] = GReal(0); k_out[2 * N + i] = GReal(0);
            continue;
        }
        const double mx = static_cast<double>(m[i]),
                     my = static_cast<double>(m[N + i]),
                     mz = static_cast<double>(m[2 * N + i]);
        const double Hx = static_cast<double>(H[i]),
                     Hy = static_cast<double>(H[N + i]),
                     Hz = static_cast<double>(H[2 * N + i]);
        const double cx = my * Hz - mz * Hy;     // m×H
        const double cy = mz * Hx - mx * Hz;
        const double cz = mx * Hy - my * Hx;
        // k = -m×(m×H), stored in GReal; the reductions use the stored value
        const GReal kx = static_cast<GReal>(-(my * cz - mz * cy));
        const GReal ky = static_cast<GReal>(-(mz * cx - mx * cz));
        const GReal kz = static_cast<GReal>(-(mx * cy - my * cx));
        k_out[i] = kx; k_out[N + i] = ky; k_out[2 * N + i] = kz;
        a_tq2 = fmax(a_tq2, cx * cx + cy * cy + cz * cz);
        if (m0) {
            const double dx = mx - static_cast<double>(m0[i]);
            const double dy = my - static_cast<double>(m0[N + i]);
            const double dz = mz - static_cast<double>(m0[2 * N + i]);
            const double ex = static_cast<double>(k0[i])         - static_cast<double>(kx);
            const double ey = static_cast<double>(k0[N + i])     - static_cast<double>(ky);
            const double ez = static_cast<double>(k0[2 * N + i]) - static_cast<double>(kz);
            const double dm2 = dx * dx + dy * dy + dz * dz;
            a_dmdm += dm2;
            a_dmdk += dx * ex + dy * ey + dz * ez;
            a_dkdk += ex * ex + ey * ey + ez * ez;
            a_dm2 = fmax(a_dm2, dm2);
        }
    }
    const int t = threadIdx.x;
    s[0][t] = a_dmdm; s[1][t] = a_dmdk; s[2][t] = a_dkdk; s[3][t] = a_dm2; s[4][t] = a_tq2;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (t < w) {
            s[0][t] += s[0][t + w];
            s[1][t] += s[1][t + w];
            s[2][t] += s[2][t + w];
            s[3][t] = fmax(s[3][t], s[3][t + w]);
            s[4][t] = fmax(s[4][t], s[4][t + w]);
        }
        __syncthreads();
    }
    if (t == 0)
        for (int r = 0; r < kBBNRed; ++r) part[blockIdx.x * kBBNRed + r] = s[r][0];
}

// Single-block final reduction of the per-block partials (deterministic).
__global__ void bb_final_reduce_kernel(const double* __restrict__ part, int nb,
                                       double* __restrict__ out)
{
    __shared__ double s[kBBNRed][kBBBlock];
    const int t = threadIdx.x;
    double a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
    for (int b = t; b < nb; b += blockDim.x) {
        a0 += part[b * kBBNRed + 0];
        a1 += part[b * kBBNRed + 1];
        a2 += part[b * kBBNRed + 2];
        a3 = fmax(a3, part[b * kBBNRed + 3]);
        a4 = fmax(a4, part[b * kBBNRed + 4]);
    }
    s[0][t] = a0; s[1][t] = a1; s[2][t] = a2; s[3][t] = a3; s[4][t] = a4;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (t < w) {
            s[0][t] += s[0][t + w];
            s[1][t] += s[1][t + w];
            s[2][t] += s[2][t + w];
            s[3][t] = fmax(s[3][t], s[3][t + w]);
            s[4][t] = fmax(s[4][t], s[4][t + w]);
        }
        __syncthreads();
    }
    if (t == 0)
        for (int r = 0; r < kBBNRed; ++r) out[r] = s[r][0];
}

}  // namespace

MinimizeBBGPU::MinimizeBBGPU(const StructuredGrid& grid)
    : grid_(&grid), N_(static_cast<size_t>(grid.size())) {
    const size_t bytes = 3 * N_ * sizeof(GReal);
    CUDA_CHECK(cudaMalloc(&d_m_,  bytes));
    CUDA_CHECK(cudaMalloc(&d_m0_, bytes));
    CUDA_CHECK(cudaMalloc(&d_k_,  bytes));
    CUDA_CHECK(cudaMalloc(&d_k0_, bytes));
    CUDA_CHECK(cudaMalloc(&d_H_,  bytes));
    n_blocks_ = static_cast<int>(std::min<size_t>(
        (N_ + kBBBlock - 1) / kBBBlock, static_cast<size_t>(kBBMaxBlocks)));
    if (n_blocks_ < 1) n_blocks_ = 1;
    CUDA_CHECK(cudaMalloc(&d_part_, static_cast<size_t>(n_blocks_) * kBBNRed * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out_, kBBNRed * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&h_out_, kBBNRed * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_k_, 0, bytes));
    CUDA_CHECK(cudaMemset(d_k0_, 0, bytes));
    stream_ = acquire_solver_stream();
}

MinimizeBBGPU::~MinimizeBBGPU() {
    cudaFree(d_m_); cudaFree(d_m0_); cudaFree(d_k_); cudaFree(d_k0_); cudaFree(d_H_);
    if (d_active_) cudaFree(d_active_);
    cudaFree(d_part_); cudaFree(d_out_);
    if (h_out_) cudaFreeHost(h_out_);
    release_solver_stream(stream_);   // pooled (gpu_stream_pool.hpp)
}

void MinimizeBBGPU::upload(const VectorField3D& m) {
    std::vector<GReal> buf;
    pack3N(m, N_, buf);
    CUDA_CHECK(cudaMemcpy(d_m_, buf.data(), 3 * N_ * sizeof(GReal), cudaMemcpyHostToDevice));
}

void MinimizeBBGPU::download(VectorField3D& m) const {
    std::vector<GReal> buf(3 * N_);
    CUDA_CHECK(cudaMemcpy(buf.data(), d_m_, 3 * N_ * sizeof(GReal), cudaMemcpyDeviceToHost));
    unpack3N(buf, N_, m);
}

void MinimizeBBGPU::sync_active() {
    if (ms_active_.empty() && mask_active_.empty()) {
        if (d_active_) { cudaFree(d_active_); d_active_ = nullptr; }
        return;
    }
    std::vector<unsigned char> a(N_, 1);
    for (size_t i = 0; i < N_; ++i) {
        if (!ms_active_.empty())   a[i] = static_cast<unsigned char>(a[i] & ms_active_[i]);
        if (!mask_active_.empty()) a[i] = static_cast<unsigned char>(a[i] & mask_active_[i]);
    }
    if (!d_active_) CUDA_CHECK(cudaMalloc(&d_active_, N_));
    CUDA_CHECK(cudaMemcpy(d_active_, a.data(), N_, cudaMemcpyHostToDevice));
}

void MinimizeBBGPU::set_Ms_field(const ScalarField3D& Ms) {
    if (static_cast<size_t>(Ms.size()) != N_)
        throw std::invalid_argument("MinimizeBBGPU::set_Ms_field: size mismatch");
    ms_active_.assign(N_, 1);
    for (size_t i = 0; i < N_; ++i)
        ms_active_[i] = Ms[static_cast<Index>(i)] != Real{0} ? 1 : 0;
    sync_active();
}

void MinimizeBBGPU::clear_Ms_field() { ms_active_.clear(); sync_active(); }

void MinimizeBBGPU::set_mask(const GeomMask& mask) {
    if (static_cast<size_t>(mask.size()) != N_)
        throw std::invalid_argument("MinimizeBBGPU::set_mask: size mismatch");
    mask_active_.assign(N_, 1);
    for (size_t i = 0; i < N_; ++i)
        mask_active_[i] = mask[static_cast<Index>(i)] >= Real{0.5} ? 1 : 0;
    sync_active();
}

void MinimizeBBGPU::clear_mask() { mask_active_.clear(); sync_active(); }

void MinimizeBBGPU::compute_H_eff(const Material& mat, IDemagGPU& demag,
                                  ExchangeFieldGPU& exch, ZeemanFieldGPU& zeeman,
                                  UniaxialAnisotropyFieldGPU* aniso) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    demag.set_stream(stream_);
    exch.set_stream(stream_);
    zeeman.set_stream(stream_);
    if (aniso) aniso->set_stream(stream_);
    CUDA_CHECK(cudaMemsetAsync(d_H_, 0, 3 * N_ * sizeof(GReal), s));
    demag.accumulate_gpu_ptr(d_m_, mat, d_H_);
    exch.accumulate_gpu_ptr(d_m_, mat, d_H_);
    zeeman.accumulate_gpu_ptr(d_m_, mat, d_H_);
    if (aniso) aniso->accumulate_gpu_ptr(d_m_, mat, d_H_);
}

void MinimizeBBGPU::compute_H_eff(const Material& mat, IDemagGPU& demag,
                                  FieldSumGPU& extra_fields) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    demag.set_stream(stream_);
    extra_fields.set_stream(stream_);
    CUDA_CHECK(cudaMemsetAsync(d_H_, 0, 3 * N_ * sizeof(GReal), s));
    extra_fields.accumulate_gpu_ptr(d_m_, mat, d_H_);
    demag.accumulate_gpu_ptr(d_m_, mat, d_H_);
}

void MinimizeBBGPU::cayley_update(double h) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    const int N = static_cast<int>(N_);
    const int grd = (N + kBBBlock - 1) / kBBBlock;
    bb_cayley_kernel<<<grd, kBBBlock, 0, s>>>(d_m_, d_m0_, d_k0_, d_active_, h, N);
    MICROMAG_KERNEL_CHECK();
}

void MinimizeBBGPU::torque_and_reduce(bool with_diff) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream_);
    const int N = static_cast<int>(N_);
    bb_torque_reduce_kernel<<<n_blocks_, kBBBlock, 0, s>>>(
        d_m_, d_H_, d_k_, with_diff ? d_m0_ : nullptr, with_diff ? d_k0_ : nullptr,
        d_active_, d_part_, N);
    MICROMAG_KERNEL_CHECK();
    bb_final_reduce_kernel<<<1, kBBBlock, 0, s>>>(d_part_, n_blocks_, d_out_);
    MICROMAG_KERNEL_CHECK();
    CUDA_CHECK(cudaMemcpyAsync(h_out_, d_out_, kBBNRed * sizeof(double),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
}

template <class FieldEval>
int MinimizeBBGPU::run_impl(FieldEval&& eval_H, const Options& opts) {
    if (opts.samples < 1)
        throw std::invalid_argument("MinimizeBBGPU::run(): samples must be >= 1");
    if (opts.max_steps < 0)
        throw std::invalid_argument("MinimizeBBGPU::run(): max_steps must be >= 0");
    if (!std::isfinite(static_cast<double>(opts.h_init)))
        throw std::invalid_argument("MinimizeBBGPU::run(): h_init must be finite");

    converged_ = false;
    steps_ = 0;
    history_.clear();
    BBStepControl ctrl(opts.samples, opts.stop_max_dm, opts.h_init);

    // Initial torque k(m).
    eval_H();
    torque_and_reduce(false);
    max_torque_ = std::sqrt(h_out_[4]);
    last_h_ = ctrl.h();
    last_max_dm_ = window_max_dm_ = 0.0;
    if (opts.wall_clock_s == Real{0}) return 0;   // mumax3: zero steps

    const auto t_start = std::chrono::steady_clock::now();

    for (int step = 0; step < opts.max_steps; ++step) {
        const double h = ctrl.h();
        std::swap(d_m_, d_m0_);       // m0 ← previous m
        std::swap(d_k_, d_k0_);       // k0 ← previous torque
        cayley_update(h);             // d_m_ ← Cayley(m0, k0, h), normalised
        eval_H();                     // ONE field evaluation per step
        torque_and_reduce(true);      // d_k_, reductions, one D2H (5 doubles)

        const double dmdm = h_out_[0], dmdk = h_out_[1], dkdk = h_out_[2];
        const double max_dm = std::sqrt(h_out_[3]);
        max_torque_ = std::sqrt(h_out_[4]);
        steps_ = step + 1;
        if (opts.record_history)
            history_.push_back({h, max_dm, dmdm, dmdk, dkdk, max_torque_});

        if (ctrl.update(step, dmdm, dmdk, dkdk, max_dm)) {
            converged_ = true;
            break;
        }
        if (opts.wall_clock_s > Real{0}) {
            const double el = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start).count();
            if (el >= static_cast<double>(opts.wall_clock_s)) break;
        }
    }

    last_max_dm_   = ctrl.last_max_dm();
    window_max_dm_ = ctrl.window_max();
    last_h_        = ctrl.h();
    if (!converged_ && steps_ >= opts.max_steps && opts.throw_on_max)
        throw std::runtime_error(
            "MinimizeBBGPU::run(): max_steps reached without convergence");
    return steps_;
}

int MinimizeBBGPU::run(const Material& mat, IDemagGPU& demag,
                       ExchangeFieldGPU& exch, ZeemanFieldGPU& zeeman,
                       UniaxialAnisotropyFieldGPU* aniso, Options opts) {
    return run_impl([&] { compute_H_eff(mat, demag, exch, zeeman, aniso); }, opts);
}

int MinimizeBBGPU::run(const Material& mat, IDemagGPU& demag,
                       FieldSumGPU& extra_fields, Options opts) {
    return run_impl([&] { compute_H_eff(mat, demag, extra_fields); }, opts);
}

}  // namespace micromag

#endif // MICROMAG_CUDA



