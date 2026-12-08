#pragma once

#include <vector>
// relax_gpu.hpp — GPU-side energy minimisation (relax / minimize).
// All convergence checking stays on GPU; only ONE scalar D2H per check.
// Requires MICROMAG_CUDA=1.

#ifdef MICROMAG_CUDA

#include "demag_gpu_iface.hpp"
#include "effective_field_gpu_iface.hpp"
#include "exchange_gpu.hpp"
#include "field.hpp"
#include "field_kernels_gpu.hpp"
#include "gpu_real.hpp"
#include "grid.hpp"
#include "material.hpp"
#include "minimize_bb.hpp"
#include "types.hpp"

namespace micromag {

class GeomMask;

// ---------------------------------------------------------------------------
// RelaxGPU — damping-only LLG energy minimisation, fully on GPU.
//
// Algorithm: mumax3 Relax() equivalent
//   dm/dt = -γ'αμ₀ m×(m×H_eff)  (NO precession term)
//   Fixed Euler step, convergence when max|m×H_eff| < threshold [A/m].
//
// WHAT THIS IS FOR
//   A fast route to *an* energy minimum when you only need the relaxed texture
//   and do NOT need the path there to be physically faithful (e.g. settling a
//   film/vortex before a measurement, hysteresis inner loops).
//
// IMPORTANT — this is NOT a dynamics integrator, and it does NOT use mat.alpha:
//   * The damping rate is set by RelaxGPUOptions.alpha_relax (default 1.0),
//     NOT by Material::alpha. Changing mat.alpha has zero effect here.
//   * There is no precession term, so RelaxGPU cannot represent low-damping
//     dynamics. Used as a stand-in for a gentle (small-α) relaxation it will
//     OVER-DAMP and can artificially annihilate a metastable texture such as a
//     skyrmion near D_c — giving a phase map that disagrees with a real-LLG run.
//   * For a physically faithful relaxation at a chosen damping, or for any
//     metastability question, integrate the full LLG instead with
//     RK4IntegratorGPU / RK45IntegratorGPU / HeunIntegratorGPU (they honour
//     mat.alpha and include precession). See MinimizeGPU below for a pure
//     energy minimiser that instead preserves the seeded topology.
//   * Cross-code note: this mirrors mumax3's Relax() (also precession-free),
//     so RelaxGPU-vs-Relax() is a fair pairing; do NOT compare it against a
//     real-LLG Run() and expect the same basin. (See docs/USER_GUIDE.md §4.4.)
//
// Usage:
//   RelaxGPU relax(grid);
//   relax.upload(m0);
//   relax.run(mat, demag, exch, zeeman);  // blocks until converged
//   relax.download(m_out);
// ---------------------------------------------------------------------------
// Hoisted to namespace scope (see RK45IntegratorGPUOptions note) so the
// `Options opts = {}` default arguments below compile on GCC. The in-class
// `using` alias preserves RelaxGPU::Options for callers and Python bindings.
struct RelaxGPUOptions {
    Real alpha_relax   = 1.0;    // effective damping DURING RELAXATION ONLY —
                                 // this is what RelaxGPU uses, NOT Material::alpha.
                                 // 1.0 = fastest descent; lower it only to soften
                                 // the (still precession-free) relaxation path.
    Real threshold     = 1.0;    // |m×H|_max [A/m]
    Real dt            = 1e-12;  // fixed step [s]
    int  max_steps     = 500'000;
    int  check_every   = 200;    // convergence check interval (GPU iterations)
    bool throw_on_max  = false;  // throw if max_steps reached without convergence
    bool limit_dt      = true;   // cap dt at relax_stable_dt() (half the explicit-
                                 // Euler limit, see relax_stability.hpp). Above
                                 // the limit the relaxation never converges and
                                 // the returned state is round-off driven.
                                 // false = use dt as given (v1.1.0 and earlier).
    // Stall stop (v1.3.0): end the run when the max torque is already below
    // stall_gate*threshold AND has not reached a new minimum for
    // `stall_checks` consecutive convergence checks (stall_checks*check_every
    // steps). 0 disables it. The gate keeps it from firing on the long
    // non-monotone transients a relax can have far from equilibrium (measured:
    // up to 12 checks at >100 A/m on a 111k-cell Co strip in float64). The
    // float32 build turns it on by default because its torque noise floor
    // (~1-4 A/m on that strip) can sit above the 1 A/m threshold, in which case
    // the run would otherwise spin to max_steps with no progress; the double
    // build keeps the v1.2 behaviour (off).
    // stopped_by_stall() / converged() report which way the last run ended.
    Real stall_gate    = 100.0;
#ifdef MICROMAG_FLOAT32
    int  stall_checks  = 50;
#else
    int  stall_checks  = 0;
#endif
};

class RelaxGPU {
public:
    using Options = RelaxGPUOptions;

    explicit RelaxGPU(const StructuredGrid& grid);
    ~RelaxGPU();

    RelaxGPU(const RelaxGPU&)            = delete;
    RelaxGPU& operator=(const RelaxGPU&) = delete;

    void upload(const VectorField3D& m);
    void download(VectorField3D& m) const;

    // Fixed-field overload.
    int run(const Material& mat,
            IDemagGPU& demag,
            ExchangeFieldGPU& exch,
            ZeemanFieldGPU& zeeman,
            UniaxialAnisotropyFieldGPU* aniso = nullptr,
            Options opts = {});

    // FieldSumGPU overload — supports DMI, cubic anisotropy, etc.
    int run(const Material& mat, IDemagGPU& demag,
            FieldSumGPU& extra_fields, Options opts = {});

    double max_torque_now(const Material& mat,
                          IDemagGPU& demag,
                          ExchangeFieldGPU& exch,
                          ZeemanFieldGPU& zeeman,
                          UniaxialAnisotropyFieldGPU* aniso = nullptr);

    double max_torque_now(const Material& mat, IDemagGPU& demag,
                          FieldSumGPU& extra_fields);

    const StructuredGrid& grid() const { return *grid_; }
    // Step [s] actually used by the last run() (after the limit_dt cap).
    double last_dt() const { return last_dt_; }
    // How the last run() ended: torque < threshold, stalled (see
    // Options::stall_checks), or neither (max_steps reached).
    bool converged() const { return converged_; }
    bool stopped_by_stall() const { return stalled_; }
    // Max |m×H| [A/m] at the last convergence check of the last run().
    double last_max_torque() const { return last_torque_; }

private:
    const StructuredGrid* grid_;
    size_t                N_;
    double                last_dt_ = 0.0;
    bool                  converged_ = false;
    bool                  stalled_   = false;
    double                last_torque_ = -1.0;

    GReal*  d_m_  = nullptr;   // [3N] current magnetisation (GReal for P11 float32)
    GReal*  d_H_  = nullptr;   // [3N] effective field scratch
    double* d_max_= nullptr;   // [1] reduction scalar output (CUB); stays double
    double* d_percell_ = nullptr; // [N] per-cell scratch (|m×H|² for CUB Max)
    void*   d_cub_tmp_ = nullptr; // CUB DeviceReduce temp storage (lazily sized)
    size_t  cub_bytes_ = 0;
    void*   stream_= nullptr;

    // Per-cell |m×H|² then cub::DeviceReduce::Max → sqrt = max torque [A/m].
    // Assumes d_H_ already holds H_eff for d_m_src.
    double reduce_max_torque(const GReal* d_m_src);

    void compute_H_eff(const Material& mat,
                       IDemagGPU& demag,
                       ExchangeFieldGPU& exch,
                       ZeemanFieldGPU& zeeman,
                       UniaxialAnisotropyFieldGPU* aniso);

    void compute_H_eff(const Material& mat, IDemagGPU& demag,
                       FieldSumGPU& extra_fields);
};

// ---------------------------------------------------------------------------
// MinimizeGPU — steepest-descent energy minimisation on GPU.
//
// Uses the same damping-only step as RelaxGPU but with adaptive step size:
// grows dt on successful energy decrease, shrinks on energy increase.
// Requires GPU energy computation (dot-product reduction).
//
// BEHAVIOUR TO KNOW BEFORE YOU USE IT:
//   * Like RelaxGPU this is a geometric energy minimiser, NOT an LLG integrator
//     (no precession; Material::alpha is irrelevant to the descent).
//   * As a steepest-descent method it converges to the NEAREST local minimum,
//     so it PRESERVES the seeded topology: seed a skyrmion and MinimizeGPU keeps
//     it in every cell, even deep in the uniform region where the ground state
//     has none. That makes it excellent for cleanly settling a *single* intended
//     texture, but it OVER-STATES the skyrmion-stable area if you use it to map a
//     phase diagram from a fixed seed (it reports metastability, not the ground
//     state). mumax3's Minimize(), by contrast, escapes the seed more readily.
//   * Want the ground-state / relaxed boundary instead? Integrate the real LLG
//     (RK45IntegratorGPU) or compare against mumax3 with a matched operator.
//     See docs/USER_GUIDE.md §4.4 and the showcase phase-diagram case study.
// ---------------------------------------------------------------------------
struct MinimizeGPUOptions {
    Real threshold   = 1.0;    // |m×H|_max [A/m]
    Real dt_init     = 1e-12;
    Real dt_max      = 1e-10;
    Real dt_min      = 1e-17;
    int  max_steps   = 200'000;
    int  check_every = 100;
    bool throw_on_max = false;
};

class MinimizeGPU {
public:
    using Options = MinimizeGPUOptions;

    explicit MinimizeGPU(const StructuredGrid& grid);
    ~MinimizeGPU();

    MinimizeGPU(const MinimizeGPU&)            = delete;
    MinimizeGPU& operator=(const MinimizeGPU&) = delete;

    void upload(const VectorField3D& m);
    void download(VectorField3D& m) const;

    // Optional per-cell Ms: weights the line-search energy per cell
    // (E = -mu0/2 sum Ms_i m.H dV). Without it the uniform mat.Ms is used.
    void set_Ms_field(const ScalarField3D& Ms);
    void clear_Ms_field();
    bool has_Ms_field() const { return ms_weighted_; }

    // Fixed-field overload.
    int run(const Material& mat,
            IDemagGPU& demag,
            ExchangeFieldGPU& exch,
            ZeemanFieldGPU& zeeman,
            UniaxialAnisotropyFieldGPU* aniso = nullptr,
            Options opts = {});

    // FieldSumGPU overload.
    int run(const Material& mat, IDemagGPU& demag,
            FieldSumGPU& extra_fields, Options opts = {});

    const StructuredGrid& grid() const { return *grid_; }

private:
    const StructuredGrid* grid_;
    size_t                N_;

    GReal*  d_m_       = nullptr;   // [3N] current magnetisation
    GReal*  d_m_trial_ = nullptr;   // [3N] trial step
    GReal*  d_H_       = nullptr;   // [3N] effective field scratch
    double* d_max_     = nullptr;   // [1] reduction scalar output (CUB); stays double
    double* d_energy_  = nullptr;   // [N] per-cell scratch (m·H or |m×H|²); double
    double* d_Ms_w_    = nullptr;   // [N] optional per-cell Ms weight for the
                                    // line-search energy (null = uniform mat.Ms).
                                    // Layered grids: always allocated and holds
                                    // [Ms_i *] V_i/V_ref (V_ref = layer-0 volume).
    bool    ms_weighted_ = false;   // d_Ms_w_ includes Ms (set_Ms_field called)
    std::vector<double> vol_w_;     // layered only: V_i / V_ref per cell (empty = uniform)
    void*   d_cub_tmp_ = nullptr;   // CUB DeviceReduce temp storage (lazily sized)
    size_t  cub_bytes_ = 0;
    void*   stream_= nullptr;

    // CUB reductions over d_energy_ (assume d_H_ holds H_eff for d_m_src).
    double reduce_max_torque(const GReal* d_m_src);   // Max → sqrt = |m×H|max [A/m]
    double reduce_mdotH_sum(const GReal* d_m_src);    // Sum of m·H (unscaled)
    double reduce_mdotV_sum(const GReal* d_m_src, const Vec3& v);  // Sum of w·m·v

    // Line-search score S(m) = Σ w m·H(m) + Σ w m·H_zee  (d_H_ must hold H(m)).
    // E = -mu0/2 Ms dV · S exactly for fields linear in m (exchange, DMI,
    // demag, uniaxial K1) plus the uniform Zeeman field, whose energy carries
    // no factor 1/2. LOWER energy = HIGHER score.
    double line_score(const GReal* d_m_src, const Vec3& H_zee);

    double compute_energy(const Material& mat,
                          IDemagGPU& demag,
                          ExchangeFieldGPU& exch,
                          ZeemanFieldGPU& zeeman,
                          UniaxialAnisotropyFieldGPU* aniso);

    double compute_energy(const Material& mat, IDemagGPU& demag,
                          FieldSumGPU& extra_fields);

    void compute_H_eff_for(GReal* d_m_src,
                           const Material& mat,
                           IDemagGPU& demag,
                           ExchangeFieldGPU& exch,
                           ZeemanFieldGPU& zeeman,
                           UniaxialAnisotropyFieldGPU* aniso);

    void compute_H_eff_for(GReal* d_m_src, const Material& mat,
                           IDemagGPU& demag, FieldSumGPU& extra_fields);
};

// ---------------------------------------------------------------------------
// MinimizeBBGPU — Barzilai–Borwein steepest-descent minimiser (mumax3
// Minimize(); Exl et al., J. Appl. Phys. 115, 17D118 (2014)).
//
// Per step: one fused Cayley update + normalise kernel, ONE field evaluation,
// one fused torque + multi-reduction kernel (dm·dm, dm·dk, dk·dk, max|dm|,
// max|m×H|, accumulated in DOUBLE also in the float32 build) and a single
// small D2H (5 doubles). No energy evaluation, no line search: non-monotone.
// Stops when max|Δm| over the last `samples` steps <= stop_max_dm, a
// dimensionless criterion that is not limited by float32 energy resolution
// (MinimizeGPU's energy line search stalls in the float32 build).
//
// Algorithm, units (h in m/A = μ0 × mumax3's 1/T) and the round-off-level
// differences from mumax3 are documented in minimize_bb.hpp; the CPU float64
// reference minimize_bb() (solver.hpp) follows the same steps.
//
// WHEN TO USE WHICH (docs/USER_GUIDE.md §4.4):
//   * near equilibrium (after a small field step, settling a seeded texture):
//     MinimizeBBGPU — fewest steps.
//   * far from equilibrium (random start, right after a large field change):
//     RelaxGPU first, then MinimizeBBGPU. BB is non-monotone and can reach a
//     different local minimum than the damped path.
//   * MinimizeGPU remains available (monotone energy line search, preserves a
//     seeded topology; unsuitable for float32).
//
// Masked / non-magnetic cells: cells with m = 0 (geometry mask applied to m)
// are inert automatically; set_Ms_field() / set_mask() mark Ms == 0 /
// mask < 0.5 cells inactive (zero torque, never moved, excluded from the
// reductions — mumax3 "no torque to Msat==0 cells").
// ---------------------------------------------------------------------------
struct MinimizeBBGPUOptions {
    Real stop_max_dm   = 1e-6;                // mumax3 MinimizerStop
    int  samples       = 10;                  // mumax3 MinimizerSamples
    Real h_init        = bb_default_h_init;   // [m/A] = μ0 · 1e-4 T⁻¹
    int  max_steps     = 10'000'000;
    Real wall_clock_s  = -1.0;                // <0 off; 0 = take no step (mumax3)
    bool throw_on_max  = false;               // throw if max_steps hit unconverged
    bool record_history = false;              // keep per-step MinimizeBBStep records
};

class MinimizeBBGPU {
public:
    using Options = MinimizeBBGPUOptions;

    explicit MinimizeBBGPU(const StructuredGrid& grid);
    ~MinimizeBBGPU();

    MinimizeBBGPU(const MinimizeBBGPU&)            = delete;
    MinimizeBBGPU& operator=(const MinimizeBBGPU&) = delete;

    void upload(const VectorField3D& m);
    void download(VectorField3D& m) const;

    // Cells with Ms == 0 become inactive (zero torque, excluded).
    void set_Ms_field(const ScalarField3D& Ms);
    void clear_Ms_field();
    // Cells with mask < 0.5 become inactive.
    void set_mask(const GeomMask& mask);
    void clear_mask();
    bool has_active_mask() const { return d_active_ != nullptr; }

    // Fixed-field overload. Returns the number of BB steps taken.
    int run(const Material& mat,
            IDemagGPU& demag,
            ExchangeFieldGPU& exch,
            ZeemanFieldGPU& zeeman,
            UniaxialAnisotropyFieldGPU* aniso = nullptr,
            Options opts = {});

    // FieldSumGPU overload.
    int run(const Material& mat, IDemagGPU& demag,
            FieldSumGPU& extra_fields, Options opts = {});

    bool   converged()     const { return converged_; }
    int    steps()         const { return steps_; }
    double last_max_dm()   const { return last_max_dm_; }    // last step
    double window_max_dm() const { return window_max_dm_; }  // stop quantity
    double max_torque()    const { return max_torque_; }     // final max|m×H| [A/m]
    double last_h()        const { return last_h_; }         // next BB step [m/A]
    const std::vector<MinimizeBBStep>& history() const { return history_; }

    const StructuredGrid& grid() const { return *grid_; }

private:
    const StructuredGrid* grid_;
    size_t                N_;

    GReal*  d_m_   = nullptr;   // [3N] current m
    GReal*  d_m0_  = nullptr;   // [3N] m before the step
    GReal*  d_k_   = nullptr;   // [3N] torque k = -m×(m×H) at m
    GReal*  d_k0_  = nullptr;   // [3N] torque at m0
    GReal*  d_H_   = nullptr;   // [3N] effective field scratch
    unsigned char* d_active_ = nullptr;   // [N] optional activity mask
    double* d_part_ = nullptr;  // [n_blocks*5] per-block partials
    double* d_out_  = nullptr;  // [5] final reductions
    double* h_out_  = nullptr;  // [5] pinned host copy
    int     n_blocks_ = 1;
    void*   stream_ = nullptr;

    std::vector<unsigned char> ms_active_, mask_active_;   // host flags (empty = unset)
    void sync_active();

    bool   converged_ = false;
    int    steps_ = 0;
    double last_max_dm_ = 0.0, window_max_dm_ = 0.0, max_torque_ = 0.0, last_h_ = 0.0;
    std::vector<MinimizeBBStep> history_;

    // k = -m×(m×H) for d_m_ (d_H_ must hold H(d_m_)), plus reductions against
    // (d_m0_, d_k0_) when with_diff. Results → h_out_[0..4] after one D2H:
    // dm·dm, dm·dk, dk·dk, max|dm|², max|m×H|².
    void torque_and_reduce(bool with_diff);
    void cayley_update(double h);

    template <class FieldEval>
    int run_impl(FieldEval&& eval_H, const Options& opts);

    void compute_H_eff(const Material& mat, IDemagGPU& demag,
                       ExchangeFieldGPU& exch, ZeemanFieldGPU& zeeman,
                       UniaxialAnisotropyFieldGPU* aniso);
    void compute_H_eff(const Material& mat, IDemagGPU& demag,
                       FieldSumGPU& extra_fields);
};

}  // namespace micromag

#endif // MICROMAG_CUDA
