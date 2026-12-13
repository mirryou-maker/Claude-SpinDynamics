// heun_integrator_gpu.cu — G8: GPU Heun integrator (SLLG finite-T)
//
// Stratonovich Heun scheme:
//   1. Generate η^n once per step: N(0, σ) via cuRAND
//      σ = sqrt(2α k_B T / (μ₀ Ms γ₀ V Δt))  [A/m]
//
//   Predictor:
//     H = H_eff(m^n) + η^n
//     k1 = f(m^n, H)
//     m_pred = normalize(m^n + dt·k1)
//
//   Corrector (SAME η^n — Stratonovich):
//     H = H_eff(m_pred) + η^n
//     k2 = f(m_pred, H)
//     m^{n+1} = normalize(m^n + dt/2*(k1 + k2))
//
// T_K=0: ?=0, cuRAND skipped, gives deterministic Heun ODE integrator.
//
// GPUMagState buffer reuse:
//   d_m_     → m^n
//   d_m0_    → m_pred
//   d_ki_    → k1
//   d_k_acc_ → k2

#ifdef MICROMAG_CUDA

#include <cuda_runtime.h>
#include <curand.h>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <string>

#include "micromag/cuda_sync_debug.hpp"
#include "micromag/field_kernels_gpu.hpp"
#include "micromag/gpu_real.hpp"
#include "micromag/heun_integrator_gpu.hpp"
#include "micromag/rk4_gpu.hpp"
#include "micromag/spin_torque_gpu.hpp"
#include "micromag/types.hpp"

#define CUDA_CHECK(call)                                                \
    do {                                                                \
        cudaError_t _e = (call);                                        \
        if (_e != cudaSuccess)                                          \
            throw std::runtime_error(std::string("CUDA(heun): ")       \
                                   + cudaGetErrorString(_e));           \
    } while (0)
#define CURAND_CHECK(call)                                              \
    do {                                                                \
        curandStatus_t _r = (call);                                     \
        if (_r != CURAND_STATUS_SUCCESS)                                \
            throw std::runtime_error("cuRAND error " +                  \
                                     std::to_string((int)_r));          \
    } while (0)

namespace micromag {

// ---------------------------------------------------------------------------
// P4-style CUDA Graph helpers (same logic as rk4_integrator_gpu.cu)
// ---------------------------------------------------------------------------
static unsigned long long fixed_field_revision(
    const IDemagGPU& demag, const ExchangeFieldGPU& exch,
    const ZeemanFieldGPU& zeeman, const UniaxialAnisotropyFieldGPU* aniso) {
    unsigned long long r = mix_graph_revision(demag.revision(), exch.revision());
    r = mix_graph_revision(r, zeeman.revision());
    return mix_graph_revision(r, aniso ? aniso->revision() : 0ull);
}

static void heun_free_graph(void*& exec_v) {
    if (exec_v) {
        cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec_v));
        exec_v = nullptr;
    }
}

template<class F>
static bool heun_do_capture(cudaStream_t s, void*& exec_out, F body) {
    heun_free_graph(exec_out);
#ifdef MICROMAG_VKFFT
    body();
    return false;
#endif
    static const bool profiling_active =
        (std::getenv("MICROMAG_DEMAG_PROFILE") != nullptr);
    if (profiling_active) { body(); return false; }

    cudaError_t begin_err = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    if (begin_err != cudaSuccess) { cudaGetLastError(); body(); return false; }
    bool body_ok = true;
    try { body(); } catch (...) { body_ok = false; }
    cudaGraph_t g = nullptr;
    cudaError_t end_err = cudaStreamEndCapture(s, &g);
    if (!body_ok || end_err != cudaSuccess || !g) {
        if (g) cudaGraphDestroy(g);
        cudaGetLastError(); body(); return false;
    }
    cudaGraphExec_t ge = nullptr;
    cudaError_t inst_err = cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
    cudaGraphDestroy(g);
    if (inst_err != cudaSuccess) { cudaGetLastError(); body(); return false; }
    exec_out = static_cast<void*>(ge);
    return true;
}

// Layered grids: noise[c*N + idx] *= scale[layer(idx)]  (scale = sqrt(t_0/t_k)).
__global__ static void heun_scale_noise_by_layer(GReal* __restrict__ noise,
                                                 const double* __restrict__ scale,
                                                 int N, int nxy) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * N) return;
    const int k = (i % N) / nxy;
    noise[i] = static_cast<GReal>(static_cast<double>(noise[i]) * scale[k]);
}

static void heun_apply_layer_scale(void* d_noise, void* d_scale, int N, int nxy, void* s) {
    if (!d_scale) return;
    const int blk = 256, grd = (3 * N + blk - 1) / blk;
    heun_scale_noise_by_layer<<<grd, blk, 0, static_cast<cudaStream_t>(s)>>>(
        static_cast<GReal*>(d_noise), static_cast<const double*>(d_scale), N, nxy);
    MICROMAG_KERNEL_CHECK();
}

// ---------------------------------------------------------------------------
// Constructor / Destructor
// ---------------------------------------------------------------------------
HeunIntegratorGPU::HeunIntegratorGPU(const StructuredGrid& grid,
                                       Real dt, unsigned seed)
    : state_(grid), dt_(dt),
      dx_(grid.dx()), dy_(grid.dy()), dz_(grid.dz(0))
{
    // Layered grid: sigma_k = sigma(t_0) * sqrt(t_0/t_k)  (sigma ∝ 1/sqrt(V_k)).
    if (!grid.is_uniform_z()) {
        std::vector<double> sc(static_cast<size_t>(grid.nz()));
        for (Index k = 0; k < grid.nz(); ++k)
            sc[static_cast<size_t>(k)] = std::sqrt(grid.dz(0) / grid.dz(k));
        CUDA_CHECK(cudaMalloc(&d_layer_scale_, sc.size() * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_layer_scale_, sc.data(), sc.size() * sizeof(double),
                              cudaMemcpyHostToDevice));
    }
    // N_pad: 3*N rounded up to even (cuRAND requirement)
    const size_t N3 = 3 * state_.N();
    N_pad_ = (N3 % 2 == 0) ? N3 : N3 + 1;
    CUDA_CHECK(cudaMalloc(&d_noise_, N_pad_ * sizeof(GReal)));  // P11: GReal noise buffer

    curandGenerator_t gen;
    CURAND_CHECK(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT));
    CURAND_CHECK(curandSetPseudoRandomGeneratorSeed(gen, (unsigned long long)seed));
    curand_gen_ = static_cast<void*>(gen);
}

HeunIntegratorGPU::~HeunIntegratorGPU() {
    heun_free_graph(gs1_.exec);
    heun_free_graph(gs2_.exec);
    if (curand_gen_)
        curandDestroyGenerator(static_cast<curandGenerator_t>(curand_gen_));
    cudaFree(d_noise_);
    if (d_layer_scale_) cudaFree(d_layer_scale_);
}

// ---------------------------------------------------------------------------
// run_half — accumulate fields into d_H, compute torque into d_ki
// ---------------------------------------------------------------------------
void HeunIntegratorGPU::run_half(
    const Material& mat,
    const GReal*    d_m_in,
    GReal*          d_H,
    GReal*          d_ki,
    IDemagGPU& demag, ExchangeFieldGPU& exch,
    ZeemanFieldGPU& zeeman, UniaxialAnisotropyFieldGPU* aniso,
    bool add_noise)
{
    void* s = state_.stream();
    const int N = static_cast<int>(state_.N());

    // All fields are on state_.stream() (set by step()); stream ordering suffices.
    state_.zero_H();

    // Fuse exchange + zeeman + anisotropy into one kernel when all are uniform-mode.
    // Mirrors RK4::run_stage optimisation; critical for f32 where FFT is Tensor-Core-fast
    // and per-kernel graph-node overhead dominates at small grids (e.g. SP#4).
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
            d_m_in, d_H,
            state_.nx(), state_.ny(), state_.nz(),
            fx, fy, fz,
            Hext.x, Hext.y, Hext.z,
            aniso_factor, aniso_k2_factor, ux, uy, uz,
            periodic, s);
    } else {
        exch.accumulate_gpu_ptr(d_m_in, mat, d_H);
        zeeman.accumulate_gpu_ptr(d_m_in, mat, d_H);
        if (aniso)
            aniso->accumulate_gpu_ptr(d_m_in, mat, d_H);
    }
    demag.accumulate_gpu_ptr(d_m_in, mat, d_H);

    if (add_noise)
        launch_add_3N(d_H, static_cast<const GReal*>(d_noise_), N, s);

    launch_llg_torque(d_ki, d_m_in, d_H, mat.alpha, N, s);
}

// ---------------------------------------------------------------------------
// step — one complete Stratonovich Heun step (fixed-field overload)
//
// T_K=0: deterministic Heun ODE, eligible for CUDA Graph replay.
// T_K>0: cuRAND noise varies each step — Graph capture skipped.
// ---------------------------------------------------------------------------
void HeunIntegratorGPU::step(
    const Material& mat,
    IDemagGPU& demag, ExchangeFieldGPU& exch,
    ZeemanFieldGPU& zeeman, Real T_K,
    UniaxialAnisotropyFieldGPU* aniso)
{
    const int  N = static_cast<int>(state_.N());
    const Real h = dt_;
    void*      sv = state_.stream();
    cudaStream_t s = static_cast<cudaStream_t>(sv);

    demag.set_stream(sv);
    exch.set_stream(sv);
    zeeman.set_stream(sv);
    if (aniso) aniso->set_stream(sv);

    const bool thermal = (T_K > 0.0 && mat.Ms > 0.0);

    // T=0: try CUDA Graph replay
    if (!thermal) {
        // Field parameters and device pointers are baked into the captured
        // graph's kernel args; the revisions cover every setter and the object
        // identity, so any change re-captures (no manual invalidate_graph()).
        const unsigned long long rev =
            fixed_field_revision(demag, exch, zeeman, aniso);
        bool stale = !gs1_.valid || !same_material(gs1_.mat, mat) || gs1_.dt != dt_
                  || gs1_.rev != rev;
        if (stale) {
            auto body = [&] {
                run_half(mat, state_.d_m(), state_.d_H(), state_.d_ki(),
                         demag, exch, zeeman, aniso, false);
                launch_rk4_stage(state_.d_m0(), state_.d_m(), state_.d_ki(), h, N, sv);
                launch_normalize(state_.d_m0(), N, sv);
                run_half(mat, state_.d_m0(), state_.d_H(), state_.d_k_acc(),
                         demag, exch, zeeman, aniso, false);
                launch_heun_corrector(state_.d_m(), state_.d_ki(), state_.d_k_acc(),
                                      h * 0.5, N, sv);
                launch_normalize(state_.d_m(), N, sv);
            };
            gs1_.valid = heun_do_capture(s, gs1_.exec, body);
            gs1_.mat   = mat;
            gs1_.dt    = dt_;
            gs1_.rev   = rev;
            if (!gs1_.valid) { state_.sync(); return; }
        }
        CUDA_CHECK(cudaGraphLaunch(static_cast<cudaGraphExec_t>(gs1_.exec), s));
        state_.sync();
        return;
    }

    // T>0: thermal noise — cannot use Graph (cuRAND must run each step)
    if (thermal) {
        // σ = sqrt(2α k_B T / (μ₀ Ms γ₀ V dt))
        const Real V   = dx_ * dy_ * dz_;
        const Real num = 2.0 * mat.alpha * constants::k_B * T_K;
        const Real den = constants::mu_0 * constants::mu_0 * mat.Ms * constants::gamma_0 * V * h;
        const double sig = std::sqrt(num / den);

        // cuRAND: fills d_noise_[N_pad_] with N(0, sig) -- type matches GReal.
#ifdef MICROMAG_FLOAT32
        CURAND_CHECK(curandGenerateNormal(
            static_cast<curandGenerator_t>(curand_gen_),
            static_cast<float*>(d_noise_),
            static_cast<size_t>(N_pad_), 0.0f, static_cast<float>(sig)));
#else
        CURAND_CHECK(curandGenerateNormalDouble(
            static_cast<curandGenerator_t>(curand_gen_),
            static_cast<double*>(d_noise_),
            static_cast<size_t>(N_pad_), 0.0, sig));
#endif
        heun_apply_layer_scale(d_noise_, d_layer_scale_, N,
                               state_.nx() * state_.ny(), state_.stream());
    }

    // Predictor: k1 = f(m^n, H_eff + η^n);  m_pred = normalize(m^n + dt·k1)
    run_half(mat, state_.d_m(), state_.d_H(), state_.d_ki(),
             demag, exch, zeeman, aniso, thermal);
    launch_rk4_stage(state_.d_m0(), state_.d_m(), state_.d_ki(), h, N, sv);
    launch_normalize(state_.d_m0(), N, sv);

    // Corrector: k2 = f(m_pred, H_eff + η^n)  [SAME noise — Stratonovich]
    run_half(mat, state_.d_m0(), state_.d_H(), state_.d_k_acc(),
             demag, exch, zeeman, aniso, thermal);
    launch_heun_corrector(state_.d_m(), state_.d_ki(), state_.d_k_acc(),
                          h * 0.5, N, sv);
    launch_normalize(state_.d_m(), N, sv);
    state_.sync();
}

// ---------------------------------------------------------------------------
// run_half — FieldSumGPU overload
// ---------------------------------------------------------------------------
void HeunIntegratorGPU::run_half(
    const Material& mat,
    const GReal*    d_m_in,
    GReal*          d_H,
    GReal*          d_ki,
    IDemagGPU& demag, FieldSumGPU& extra_fields,
    bool add_noise,
    SpinTorqueSumGPU* torques)
{
    void* s = state_.stream();
    const int N = static_cast<int>(state_.N());

    // All fields on state_.stream() (set by step()); stream ordering suffices.
    state_.zero_H();
    extra_fields.accumulate_gpu_ptr(d_m_in, mat, d_H);
    demag.accumulate_gpu_ptr(d_m_in, mat, d_H);

    if (add_noise)
        launch_add_3N(d_H, static_cast<const GReal*>(d_noise_), N, s);

    launch_llg_torque(d_ki, d_m_in, d_H, mat.alpha, N, s);

    if (torques && torques->size() > 0)
        torques->accumulate_gpu_ptr(d_m_in, mat, d_ki);
}

// ---------------------------------------------------------------------------
// step — FieldSumGPU overload (optional spin torques, optional noise)
//
// T_K=0 without torques: CUDA Graph eligible.
// T_K=0 with torques: direct launch, never captured -- torque magnitudes (J, P,
//   theta_SH, ...) are kernel args, and a graph would keep replaying the old
//   value after e.g. stt.J changes (same policy as RK4IntegratorGPU).
// T_K>0: cuRAND noise — no Graph.
// ---------------------------------------------------------------------------
void HeunIntegratorGPU::step(
    const Material& mat, IDemagGPU& demag,
    FieldSumGPU& extra_fields,
    Real T_K, SpinTorqueSumGPU* torques)
{
    const int  N = static_cast<int>(state_.N());
    const Real h = dt_;
    void*      sv = state_.stream();
    cudaStream_t s = static_cast<cudaStream_t>(sv);

    demag.set_stream(sv);
    extra_fields.set_stream(sv);
    if (torques) torques->set_stream(sv);

    const bool thermal = (T_K > 0.0 && mat.Ms > 0.0);

    // T=0: try CUDA Graph replay
    if (!thermal) {
        auto body = [&] {
            run_half(mat, state_.d_m(), state_.d_H(), state_.d_ki(),
                     demag, extra_fields, false, torques);
            launch_rk4_stage(state_.d_m0(), state_.d_m(), state_.d_ki(), h, N, sv);
            launch_normalize(state_.d_m0(), N, sv);
            run_half(mat, state_.d_m0(), state_.d_H(), state_.d_k_acc(),
                     demag, extra_fields, false, torques);
            launch_heun_corrector(state_.d_m(), state_.d_ki(), state_.d_k_acc(),
                                  h * 0.5, N, sv);
            launch_normalize(state_.d_m(), N, sv);
        };
        if (torques && torques->size() > 0) {
            body();
            state_.sync();
            return;
        }

        // Any change of a field or demag parameter (or a different object)
        // changes the revision and forces a re-capture.
        const unsigned long long rev =
            mix_graph_revision(extra_fields.revision(), demag.revision());
        bool stale = !gs2_.valid || !same_material(gs2_.mat, mat) || gs2_.dt != dt_
                  || gs2_.rev != rev;
        if (stale) {
            gs2_.valid  = heun_do_capture(s, gs2_.exec, body);
            gs2_.mat    = mat;
            gs2_.dt     = dt_;
            gs2_.rev    = rev;
            if (!gs2_.valid) { state_.sync(); return; }
        }
        CUDA_CHECK(cudaGraphLaunch(static_cast<cudaGraphExec_t>(gs2_.exec), s));
        state_.sync();
        return;
    }

    // T>0: generate thermal noise then run directly
    const Real V   = dx_ * dy_ * dz_;
    const Real num = 2.0 * mat.alpha * constants::k_B * T_K;
    const Real den = constants::mu_0 * constants::mu_0 * mat.Ms * constants::gamma_0 * V * h;
    const double sig = std::sqrt(num / den);
#ifdef MICROMAG_FLOAT32
    CURAND_CHECK(curandGenerateNormal(
        static_cast<curandGenerator_t>(curand_gen_),
        static_cast<float*>(d_noise_),
        static_cast<size_t>(N_pad_), 0.0f, static_cast<float>(sig)));
#else
    CURAND_CHECK(curandGenerateNormalDouble(
        static_cast<curandGenerator_t>(curand_gen_),
        static_cast<double*>(d_noise_),
        static_cast<size_t>(N_pad_), 0.0, sig));
#endif
    heun_apply_layer_scale(d_noise_, d_layer_scale_, N,
                           state_.nx() * state_.ny(), state_.stream());

    run_half(mat, state_.d_m(), state_.d_H(), state_.d_ki(),
             demag, extra_fields, true, torques);
    launch_rk4_stage(state_.d_m0(), state_.d_m(), state_.d_ki(), h, N, sv);
    launch_normalize(state_.d_m0(), N, sv);
    run_half(mat, state_.d_m0(), state_.d_H(), state_.d_k_acc(),
             demag, extra_fields, true, torques);
    launch_heun_corrector(state_.d_m(), state_.d_ki(), state_.d_k_acc(),
                          h * 0.5, N, sv);
    launch_normalize(state_.d_m(), N, sv);
    state_.sync();
}

}  // namespace micromag

#endif // MICROMAG_CUDA

