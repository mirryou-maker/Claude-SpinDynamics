// rk45_integrator_gpu.cu — GPU DOPRI5 adaptive LLG integrator
//
// DOPRI5 Butcher tableau (Dormand-Prince, FSAL):
//   k1 = f(m)
//   k2 = f(m + h/5*k1)
//   k3 = f(m + h*(3/40*k1 + 9/40*k2))
//   k4 = f(m + h*(44/45*k1 - 56/15*k2 + 32/9*k3))
//   k5 = f(m + h*(19372/6561*k1 - 25360/2187*k2 + 64448/6561*k3 - 212/729*k4))
//   k6 = f(m + h*(9017/3168*k1 - 355/33*k2 + 46732/5247*k3 + 49/176*k4 - 5103/18656*k5))
//   m5 = m + h*(35/384*k1 + 500/1113*k3 + 125/192*k4 - 2187/6784*k5 + 11/84*k6)
//   k7 = f(m5)                            ← FSAL: reused as k1 of next step
//   err = h*(e1*k1 + e3*k3 + e4*k4 + e5*k5 + e6*k6 + e7*k7)
//
// Per-step D2H: one scalar double (error norm) — negligible vs. demag cost.

#ifdef MICROMAG_CUDA

#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>

#include "micromag/field_kernels_gpu.hpp"
#include "micromag/gpu_real.hpp"
#include "micromag/rk45_integrator_gpu.hpp"
#include "micromag/rk4_gpu.hpp"

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) \
        throw std::runtime_error(std::string("CUDA(rk45): ") + cudaGetErrorString(_e)); \
} while(0)

namespace micromag {

// ---------------------------------------------------------------------------
RK45IntegratorGPU::RK45IntegratorGPU(const StructuredGrid& grid, Options opts)
    : state_(grid), opts_(opts), dt_(opts.dt_init)
{
    alloc_scratch(grid.size());
}

RK45IntegratorGPU::~RK45IntegratorGPU() {
    cudaFree(d_k1_);  cudaFree(d_k2_);  cudaFree(d_k3_);  cudaFree(d_k4_);
    cudaFree(d_k5_);  cudaFree(d_k6_);  cudaFree(d_k7_);
    cudaFree(d_m5_);  cudaFree(d_err_); cudaFree(d_err_sum_);
    cudaFree(d_m_stage_);
}

void RK45IntegratorGPU::alloc_scratch(size_t N) {
    const size_t bytes3N = 3 * N * sizeof(GReal);  // P11: GReal (float or double)
    auto alloc3N = [&](GReal*& ptr) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), bytes3N));
    };
    alloc3N(d_k1_);  alloc3N(d_k2_);  alloc3N(d_k3_);  alloc3N(d_k4_);
    alloc3N(d_k5_);  alloc3N(d_k6_);  alloc3N(d_k7_);
    alloc3N(d_m5_);  alloc3N(d_err_); alloc3N(d_m_stage_);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_err_sum_), sizeof(double)));
}

// ---------------------------------------------------------------------------
// eval_ki: compute H_eff(d_m_in) and LLG torque → d_ki_out
// ---------------------------------------------------------------------------
void RK45IntegratorGPU::eval_ki(
    const Material& mat,
    IDemagGPU& demag, ExchangeFieldGPU& exch,
    ZeemanFieldGPU& zeeman, UniaxialAnisotropyFieldGPU* aniso,
    const GReal* d_m_in, GReal* d_ki_out)
{
    void*  s  = state_.stream();
    GReal* dH = state_.d_H();
    const int N = static_cast<int>(state_.N());

    // All fields run on state_.stream() (set by step()); stream ordering suffices.
    state_.zero_H();

    // Fuse exchange + zeeman + anisotropy into one kernel when all are uniform-mode.
    // RK45 runs 7 eval_ki calls per step (no CUDA Graph), so this saves
    // 33% of non-FFT kernel launches vs separate calls.
    const bool aniso_percell = aniso && aniso->has_material_field();
    if (!exch.has_material_field() && !exch.has_geometry() && !aniso_percell) {
        const double mu0Ms = constants::mu_0 * mat.Ms;
        const double edx = exch.dx(), edy = exch.dy(), edz = exch.dz();
        const double fx = (edx > 0) ? 2.0 * mat.A_exchange / (mu0Ms * edx * edx) : 0.0;
        const double fy = (edy > 0) ? 2.0 * mat.A_exchange / (mu0Ms * edy * edy) : 0.0;
        const double fz = (edz > 0) ? 2.0 * mat.A_exchange / (mu0Ms * edz * edz) : 0.0;
        double aniso_factor = 0.0, aniso_k2_factor = 0.0, ux = 0, uy = 0, uz = 1;
        if (aniso && (mat.K_uniaxial != 0.0 || mat.Ku2 != 0.0) && mu0Ms > 0) {
            Vec3 u = mat.easy_axis;
            const double unorm = std::sqrt(u.x*u.x + u.y*u.y + u.z*u.z);
            if (unorm > 1e-30) {
                ux = u.x/unorm; uy = u.y/unorm; uz = u.z/unorm;
                aniso_factor    = 2.0 * mat.K_uniaxial / mu0Ms;
                aniso_k2_factor = 4.0 * mat.Ku2        / mu0Ms;
            }
        }
        const Vec3& Hext = zeeman.H_ext();
        const bool periodic = (exch.bc() == BoundaryCondition::Periodic);
        launch_fused_local_fields(
            d_m_in, dH,
            state_.nx(), state_.ny(), state_.nz(),
            fx, fy, fz,
            Hext.x, Hext.y, Hext.z,
            aniso_factor, aniso_k2_factor, ux, uy, uz,
            periodic, s);
    } else {
        exch.accumulate_gpu_ptr(d_m_in, mat, dH);
        zeeman.accumulate_gpu_ptr(d_m_in, mat, dH);
        if (aniso)
            aniso->accumulate_gpu_ptr(d_m_in, mat, dH);
    }
    demag.accumulate_gpu_ptr(d_m_in, mat, dH);
    launch_llg_torque(d_ki_out, d_m_in, dH, mat.alpha, N, s);
}

void RK45IntegratorGPU::set_dt(Real dt) {
    if (!(dt > 0))
        throw std::invalid_argument("RK45IntegratorGPU: dt must be positive");
    dt_ = dt;
}

// True if the stored k1 belongs to the current right-hand side; records the
// new one otherwise.
bool RK45IntegratorGPU::k1_usable(const Material& mat, unsigned long long rev) {
    const bool ok = k1_valid_ && rev == k1_rev_ && same_material(mat, k1_mat_);
    k1_valid_ = ok;   // stays false if the evaluation that follows throws
    k1_rev_ = rev;
    k1_mat_ = mat;
    return ok;
}

// ---------------------------------------------------------------------------
// step — one DOPRI5 trial-accept loop; returns dt taken
// ---------------------------------------------------------------------------
Real RK45IntegratorGPU::step(
    const Material& mat,
    IDemagGPU& demag, ExchangeFieldGPU& exch,
    ZeemanFieldGPU& zeeman, UniaxialAnisotropyFieldGPU* aniso)
{
    const GReal* dm = state_.d_m();
    const int N = static_cast<int>(state_.N());
    void*  s = state_.stream();

    // Route all fields to the integrator's stream (single-stream mode).
    demag.set_stream(s);
    exch.set_stream(s);
    zeeman.set_stream(s);
    if (aniso) aniso->set_stream(s);

    unsigned long long rev = mix_graph_revision(demag.revision(), exch.revision());
    rev = mix_graph_revision(rev, zeeman.revision());
    rev = mix_graph_revision(rev, aniso ? aniso->revision() : 0ull);
    if (!k1_usable(mat, rev))
        eval_ki(mat, demag, exch, zeeman, aniso, dm, d_k1_);

    for (;;) {
        const double h = static_cast<double>(dt_);

        // Stream ordering on state_.stream() serialises all stage/eval_ki kernels.
        launch_rk4_stage(d_m_stage_, dm, d_k1_, h/5.0, N, s);
        eval_ki(mat, demag, exch, zeeman, aniso, d_m_stage_, d_k2_);

        launch_dopri5_stage3(d_m_stage_, dm, h, d_k1_, d_k2_, N, s);
        eval_ki(mat, demag, exch, zeeman, aniso, d_m_stage_, d_k3_);

        launch_dopri5_stage4(d_m_stage_, dm, h, d_k1_, d_k2_, d_k3_, N, s);
        eval_ki(mat, demag, exch, zeeman, aniso, d_m_stage_, d_k4_);

        launch_dopri5_stage5(d_m_stage_, dm, h, d_k1_, d_k2_, d_k3_, d_k4_, N, s);
        eval_ki(mat, demag, exch, zeeman, aniso, d_m_stage_, d_k5_);

        launch_dopri5_stage6(d_m_stage_, dm, h, d_k1_, d_k2_, d_k3_, d_k4_, d_k5_, N, s);
        eval_ki(mat, demag, exch, zeeman, aniso, d_m_stage_, d_k6_);

        launch_dopri5_m5(d_m5_, dm, h, d_k1_, d_k3_, d_k4_, d_k5_, d_k6_, N, s);
        eval_ki(mat, demag, exch, zeeman, aniso, d_m5_, d_k7_);

        // Error estimate + D2H scalar (launch_dopri5_err_norm syncs internally).
        launch_dopri5_err(d_err_, h, d_k1_, d_k3_, d_k4_, d_k5_, d_k6_, d_k7_, N, s);
        const double err_norm = launch_dopri5_err_norm(
            d_err_sum_, d_err_, dm, d_m5_,
            static_cast<double>(opts_.rtol),
            static_cast<double>(opts_.atol), N, s);

        const double fac_raw = opts_.safety * std::pow(1.0 / std::max(err_norm, 1e-20), 0.2);

        if (err_norm <= 1.0) {
            CUDA_CHECK(cudaMemcpyAsync(
                state_.d_m(), d_m5_, 3 * N * sizeof(GReal),
                cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(s)));
            launch_normalize(state_.d_m(), N, s);
            state_.sync();

            // FSAL: k7 → k1 for next step
            std::swap(d_k1_, d_k7_);
            k1_valid_ = true;

            dt_ = static_cast<Real>(std::min(
                static_cast<double>(opts_.dt_max),
                dt_ * std::min(static_cast<double>(opts_.fac_max), fac_raw)));
            ++n_accepted_;
            return static_cast<Real>(h);
        }

        // Reject step: reduce dt, retry (k1 still valid — m unchanged)
        dt_ = static_cast<Real>(std::max(
            static_cast<double>(opts_.dt_min),
            dt_ * std::max(static_cast<double>(opts_.fac_min), fac_raw)));
        k1_valid_ = true;
        ++n_rejected_;

        if (dt_ <= opts_.dt_min)
            throw std::runtime_error(
                "RK45IntegratorGPU: step size reached minimum — solution may be stiff");
    }
}

// ---------------------------------------------------------------------------
// eval_ki — FieldSumGPU overload (optional spin torques)
// ---------------------------------------------------------------------------
void RK45IntegratorGPU::eval_ki(
    const Material& mat, IDemagGPU& demag, FieldSumGPU& extra_fields,
    const GReal* d_m_in, GReal* d_ki_out,
    SpinTorqueSumGPU* torques)
{
    void*  s  = state_.stream();
    GReal* dH = state_.d_H();
    const int N = static_cast<int>(state_.N());

    // All on state_.stream() (set by step()); stream ordering suffices.
    state_.zero_H();
    extra_fields.accumulate_gpu_ptr(d_m_in, mat, dH);
    demag.accumulate_gpu_ptr(d_m_in, mat, dH);
    launch_llg_torque(d_ki_out, d_m_in, dH, mat.alpha, N, s);
    if (torques && torques->size() > 0)
        torques->accumulate_gpu_ptr(d_m_in, mat, d_ki_out);
}

// ---------------------------------------------------------------------------
// step — FieldSumGPU overload (no spin torques)
// ---------------------------------------------------------------------------
Real RK45IntegratorGPU::step(
    const Material& mat, IDemagGPU& demag, FieldSumGPU& extra_fields)
{
    const GReal* dm = state_.d_m();
    const int N = static_cast<int>(state_.N());
    void*  s = state_.stream();

    demag.set_stream(s);
    extra_fields.set_stream(s);

    if (!k1_usable(mat, mix_graph_revision(demag.revision(), extra_fields.revision())))
        eval_ki(mat, demag, extra_fields, dm, d_k1_);

    for (;;) {
        const double h = static_cast<double>(dt_);

        // Single-stream: no state_.sync() between stages.
        launch_rk4_stage(d_m_stage_, dm, d_k1_, h/5.0, N, s);
        eval_ki(mat, demag, extra_fields, d_m_stage_, d_k2_);

        launch_dopri5_stage3(d_m_stage_, dm, h, d_k1_, d_k2_, N, s);
        eval_ki(mat, demag, extra_fields, d_m_stage_, d_k3_);

        launch_dopri5_stage4(d_m_stage_, dm, h, d_k1_, d_k2_, d_k3_, N, s);
        eval_ki(mat, demag, extra_fields, d_m_stage_, d_k4_);

        launch_dopri5_stage5(d_m_stage_, dm, h, d_k1_, d_k2_, d_k3_, d_k4_, N, s);
        eval_ki(mat, demag, extra_fields, d_m_stage_, d_k5_);

        launch_dopri5_stage6(d_m_stage_, dm, h, d_k1_, d_k2_, d_k3_, d_k4_, d_k5_, N, s);
        eval_ki(mat, demag, extra_fields, d_m_stage_, d_k6_);

        launch_dopri5_m5(d_m5_, dm, h, d_k1_, d_k3_, d_k4_, d_k5_, d_k6_, N, s);
        eval_ki(mat, demag, extra_fields, d_m5_, d_k7_);

        launch_dopri5_err(d_err_, h, d_k1_, d_k3_, d_k4_, d_k5_, d_k6_, d_k7_, N, s);
        const double err_norm = launch_dopri5_err_norm(
            d_err_sum_, d_err_, dm, d_m5_,
            static_cast<double>(opts_.rtol),
            static_cast<double>(opts_.atol), N, s);

        const double fac_raw = opts_.safety * std::pow(1.0 / std::max(err_norm, 1e-20), 0.2);

        if (err_norm <= 1.0) {
            CUDA_CHECK(cudaMemcpyAsync(
                state_.d_m(), d_m5_, 3 * N * sizeof(GReal),
                cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(s)));
            launch_normalize(state_.d_m(), N, s);
            state_.sync();

            std::swap(d_k1_, d_k7_);
            k1_valid_ = true;

            dt_ = static_cast<Real>(std::min(
                static_cast<double>(opts_.dt_max),
                dt_ * std::min(static_cast<double>(opts_.fac_max), fac_raw)));
            ++n_accepted_;
            return static_cast<Real>(h);
        }

        dt_ = static_cast<Real>(std::max(
            static_cast<double>(opts_.dt_min),
            dt_ * std::max(static_cast<double>(opts_.fac_min), fac_raw)));
        k1_valid_ = true;
        ++n_rejected_;

        if (dt_ <= opts_.dt_min)
            throw std::runtime_error(
                "RK45IntegratorGPU: step size reached minimum - solution may be stiff");
    }
}

// ---------------------------------------------------------------------------
// step -- FieldSumGPU + SpinTorqueSumGPU overload
// ---------------------------------------------------------------------------
Real RK45IntegratorGPU::step(
    const Material& mat, IDemagGPU& demag,
    FieldSumGPU& extra_fields, SpinTorqueSumGPU& torques)
{
    const GReal* dm = state_.d_m();
    const int N = static_cast<int>(state_.N());
    void*  s = state_.stream();

    demag.set_stream(s);
    extra_fields.set_stream(s);
    torques.set_stream(s);

    const unsigned long long rev = mix_graph_revision(
        mix_graph_revision(demag.revision(), extra_fields.revision()), torques.revision());
    if (!k1_usable(mat, rev))
        eval_ki(mat, demag, extra_fields, dm, d_k1_, &torques);

    for (;;) {
        const double h = static_cast<double>(dt_);

        // Single-stream: stream ordering on state_.stream() serialises everything.
        launch_rk4_stage(d_m_stage_, dm, d_k1_, h/5.0, N, s);
        eval_ki(mat, demag, extra_fields, d_m_stage_, d_k2_, &torques);

        launch_dopri5_stage3(d_m_stage_, dm, h, d_k1_, d_k2_, N, s);
        eval_ki(mat, demag, extra_fields, d_m_stage_, d_k3_, &torques);

        launch_dopri5_stage4(d_m_stage_, dm, h, d_k1_, d_k2_, d_k3_, N, s);
        eval_ki(mat, demag, extra_fields, d_m_stage_, d_k4_, &torques);

        launch_dopri5_stage5(d_m_stage_, dm, h, d_k1_, d_k2_, d_k3_, d_k4_, N, s);
        eval_ki(mat, demag, extra_fields, d_m_stage_, d_k5_, &torques);

        launch_dopri5_stage6(d_m_stage_, dm, h, d_k1_, d_k2_, d_k3_, d_k4_, d_k5_, N, s);
        eval_ki(mat, demag, extra_fields, d_m_stage_, d_k6_, &torques);

        launch_dopri5_m5(d_m5_, dm, h, d_k1_, d_k3_, d_k4_, d_k5_, d_k6_, N, s);
        eval_ki(mat, demag, extra_fields, d_m5_, d_k7_, &torques);

        launch_dopri5_err(d_err_, h, d_k1_, d_k3_, d_k4_, d_k5_, d_k6_, d_k7_, N, s);
        const double err_norm = launch_dopri5_err_norm(
            d_err_sum_, d_err_, dm, d_m5_,
            static_cast<double>(opts_.rtol),
            static_cast<double>(opts_.atol), N, s);

        const double fac_raw = opts_.safety * std::pow(1.0 / std::max(err_norm, 1e-20), 0.2);

        if (err_norm <= 1.0) {
            CUDA_CHECK(cudaMemcpyAsync(
                state_.d_m(), d_m5_, 3 * N * sizeof(GReal),
                cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(s)));
            launch_normalize(state_.d_m(), N, s);
            state_.sync();

            std::swap(d_k1_, d_k7_);
            k1_valid_ = true;

            dt_ = static_cast<Real>(std::min(
                static_cast<double>(opts_.dt_max),
                dt_ * std::min(static_cast<double>(opts_.fac_max), fac_raw)));
            ++n_accepted_;
            return static_cast<Real>(h);
        }

        dt_ = static_cast<Real>(std::max(
            static_cast<double>(opts_.dt_min),
            dt_ * std::max(static_cast<double>(opts_.fac_min), fac_raw)));
        k1_valid_ = true;
        ++n_rejected_;

        if (dt_ <= opts_.dt_min)
            throw std::runtime_error(
                "RK45IntegratorGPU: step size reached minimum — solution may be stiff");
    }
}

}  // namespace micromag

#endif // MICROMAG_CUDA

