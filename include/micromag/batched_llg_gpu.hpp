// batched_llg_gpu.hpp — Task 2 Phase 2.1: multi-cell replica-batched LLG.
//
// Generalises BatchedMacrospinGPU (N=1) to an N-cell grid with the LOCAL
// effective fields — exchange (6-point Laplacian, Neumann BC), uniaxial
// anisotropy, Zeeman — plus Slonczewski STT and FDT thermal noise, integrated
// with Depondt–Mertens rotation (|m|=1 exact). This establishes the Task 2
// replica layout and the batched local-field kernels; the batched demag (cuFFT
// batch=R) is Phase 2.2. See CLAUDE-SD_FINITE_TEMP_ROADMAP.md Task 2, Phase 2.1.
//
// Layout: replica-OUTERMOST, component-major within a replica:
//     m[r*3N + c*N + idx],  idx = ix + nx*(iy + ny*iz),  c in {0,1,2}
// (r-outer matches the roadmap; within-replica c*N+idx matches GPUMagState so a
//  single replica reproduces the DepondtMertensGPU path bitwise.)
//
// Per replica: independent J and T (the sweep axes). F2: Ms, K1, alpha, the
// easy axis and the STT thickness d_free may also be set per replica
// (set_Ms/...; defaults = cfg, all-equal arrays reproduce the cfg run bitwise).
// Shared across replicas (NOT per replica): the grid/geometry (cell size,
// layer thicknesses, hence the demag kernel and the thermal cell volume), A,
// H_ext, P, Lambda, beta, p. Per-replica Ms enters exchange (2A/μ0Ms),
// anisotropy (2K1/μ0Ms), the STT prefactor, thermal σ and the demag source
// M = Ms_r·m (the shared Newell kernel is linear in M, so H_r = −N·(Ms_r m_r)).
//
// Layered grids (StructuredGrid(nx, ny, dx, dy, {t_0..t_{nz-1}})) are supported:
// z exchange in the energy-consistent flux form (bond k→k±1 weighs
// 1/(t_k h_{k±½}), h = mean thickness, as ExchangeField(GPU)), thermal
// σ_k ∝ 1/sqrt(dx·dy·t_k), and enable_demag() uses the layered batched demag.
// Anisotropy, Zeeman and the STT (which uses cfg.d_free, not the grid) are
// local and unchanged. get_avg_m() is thickness-weighted on a layered grid.
//
// Requires MICROMAG_CUDA=1.
#pragma once

#include <vector>

#include "micromag/grid.hpp"
#include "micromag/types.hpp"

namespace micromag {

class BatchedDemagGPU;   // Phase 2.2 (defined under MICROMAG_CUDA)

struct BatchedLLGConfig {
    Real Ms    = 580e3;    // saturation magnetisation [A/m]
    Real alpha = 0.02;     // Gilbert damping
    Real A     = 1.3e-11;  // exchange stiffness [J/m]

    Real K1    = 0.0;               // uniaxial anisotropy [J/m³]
    Vec3 easy  = {0, 0, 1};         // easy axis (normalised internally)

    Vec3 H_ext = {0, 0, 0};         // Zeeman field [A/m]

    // Slonczewski STT (J per-replica; these shared). d_free is the FM thickness.
    Real d_free = 1e-9;
    Real P      = 0.5;
    Real Lambda = 1.0;
    Real beta   = 0.0;
    // Gilbert-form STT converted to LL with alpha (default). false = legacy
    // pre-2026-11 unconverted torque (reproduce old results only).
    bool gilbert_form = true;
    Vec3 p      = {0, 0, 1};
};

class BatchedLLGGPU {
public:
    // R replicas of `grid`, fixed step dt, RNG seed. Initial m = +easy.
    BatchedLLGGPU(int R, const StructuredGrid& grid,
                  const BatchedLLGConfig& cfg, Real dt, unsigned seed = 12345u);
    ~BatchedLLGGPU();

    BatchedLLGGPU(const BatchedLLGGPU&) = delete;
    BatchedLLGGPU& operator=(const BatchedLLGGPU&) = delete;

    void set_J(const std::vector<double>& J);   // length R  [A/m²]
    void set_T(const std::vector<double>& T);   // length R  [K]

    // --- F2: per-replica material parameters (device-to-device variation) ---
    // Length-R arrays (set_easy_axis: flat [R*3], normalised per replica)
    // replacing the cfg default for every replica; uniform within a replica.
    //   Ms [A/m], K1 [J/m³], alpha [-], easy [-] (tilt; the state is not
    //   touched), d_free [m] (STT prefactor ONLY — the grid thickness, thermal
    //   volume and demag kernel stay shared; per-replica geometry is not
    //   supported with the shared Newell kernel).
    // Validation: Ms, d_free > 0; alpha >= 0; |easy| > 0.
    void set_Ms(const std::vector<double>& Ms);
    void set_K1(const std::vector<double>& K1);
    void set_alpha(const std::vector<double>& alpha);
    void set_easy_axis(const std::vector<double>& easy);   // flat [R*3]
    void set_d_free(const std::vector<double>& d_free);

    const std::vector<double>& Ms_r()     const { return Ms_r_; }
    const std::vector<double>& K1_r()     const { return K1_r_; }
    const std::vector<double>& alpha_r()  const { return alpha_r_; }
    const std::vector<double>& easy_r()   const { return easy_r_; }   // [R*3]
    const std::vector<double>& d_free_r() const { return d_r_; }

    // Philox subsequence offset (default 0): cell idx of replica r draws from
    // subsequence r*N + idx + offset. A single run (R=1) with offset = r*N
    // reproduces replica r of an R-replica batch with the same seed.
    void set_rng_offset(unsigned long long off) { rng_off_ = off; }

    // Phase 2.2: enable replica-batched demag (cuFFT batch=R, shared Newell
    // kernel). Off by default. Call before run(); the demag object lives for
    // the integrator's lifetime.
    // force_layered: use the layered (2-D FFT + layer-pair) demag engine even
    // on a uniform grid (equivalence tests / diagnostics). Layered grids always
    // use it.
    void enable_demag(bool force_layered = false);
    bool demag_enabled() const { return demag_ != nullptr; }

    // Overwrite state: flat [R*3N], m[r*3N + c*N + idx]; normalised per cell.
    void set_state(const std::vector<double>& m);
    // Set every cell of every replica to the same direction.
    void set_uniform(double mx, double my, double mz);

    // Advance ALL R replicas by n_steps (multi-kernel Depondt step, zero PCIe).
    void run(int n_steps);

    // Download state: flat [R*3N], m[r*3N + c*N + idx].
    std::vector<double> get_state() const;
    // Per-replica spatially-averaged magnetisation, flat [R*3] (mx,my,mz).
    std::vector<double> get_avg_m() const;

    int  R()          const { return R_; }
    int  N()          const { return N_; }
    long step_index() const { return step_index_; }

private:
    void substep_(unsigned long long noise_offset);
    void check_len_(const std::vector<double>& v, const char* who) const;
    void upload_params_();   // host per-replica values -> derived SoA on device

    int      R_, nx_, ny_, nz_, N_;
    double   dx_, dy_;
    StructuredGrid grid_;            // geometry (uniform or layered)
    Real     dt_;
    unsigned seed_;
    long     step_index_ = 0;
    BatchedLLGConfig cfg_;
    unsigned long long rng_off_ = 0;

    // F2 host copies of the per-replica values (defaults = cfg)
    std::vector<double> Ms_r_, K1_r_, alpha_r_, easy_r_, d_r_;
    bool   Ms_uniform_ = true;   // all Ms_r equal → demag gets the scalar Ms (pre-F2 path)

    void* d_m_  = nullptr;   // GReal [R*3N]
    void* d_m0_ = nullptr;   // GReal [R*3N] saved mⁿ
    void* d_H_  = nullptr;   // GReal [R*3N]
    void* d_w1_ = nullptr;   // GReal [R*3N] ω1/ω̄
    void* d_w2_ = nullptr;   // GReal [R*3N] ω2
    void* d_J_  = nullptr;   // double [R]
    void* d_T_  = nullptr;   // double [R]
    void* d_cz_ = nullptr;   // double [R*2nz] exchange z-bond coefficients per replica (up | down)
    void* d_prm_ = nullptr;  // double [kNP*R] derived per-replica coefficients (SoA)
    void* d_mMs_ = nullptr;  // GReal [R*3N] Ms_r·m scratch (heterogeneous-Ms demag only; lazy)
    void* d_V_  = nullptr;   // double [nz]  cell volume per layer
    std::vector<double> wlayer_;   // layered only: t_k / t_total (get_avg_m weights)

    BatchedDemagGPU* demag_ = nullptr;   // Phase 2.2 (owned; null = disabled)
};

}  // namespace micromag
