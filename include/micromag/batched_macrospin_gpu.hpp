// batched_macrospin_gpu.hpp — Task 2 Phase 2.0: replica-batched macrospin.
//
// Scope (MVP): R INDEPENDENT single-cell macrospins advanced by ONE kernel
// launch per step (replica = thread). This is the NB30 / MTJ finite-T workload
// where the per-replica Python loop leaves the GPU ~26% utilised. The batched
// path advances all R replicas in one launch → the throughput win that Task 2
// exists to deliver, before the deeper GPUMagState/field-class refactor
// (Phase 2.1+). See CLAUDE-SD_FINITE_TEMP_ROADMAP.md Task 2, Phase 2.0.
//
// Physics per replica (identical to the CPU/GPU reference paths):
//   * uniaxial anisotropy  H_ani = (2K1/μ₀Ms)(m·û)û          (per-replica K1, û, Ms: F2)
//   * Zeeman               H_ext                              (uniform, A/m)
//   * Slonczewski STT      τ = a_J[m×(m×p̂)] + b_J[m×p̂],
//                          a_J = γ₀ħJ/(e Ms d)·ε(m·p̂),  b_J = −β a_J,
//                          ε = P·Λ²/((Λ²+1)+(Λ²−1)(m·p̂))     (PER-REPLICA J)
//   * thermal (FDT)        σ = √(2α k_B T/(μ₀² Ms γ₀ V dt))   (PER-REPLICA T; α, Ms, V: F2)
// Integrator: Depondt–Mertens rotation (|m|=1 exact) with the STT folded into
// the rotation axis ω_stt = −a_J(m×p̂) − b_J p̂ (so ω_stt×m reproduces τ).
// Thermal noise: device Philox keyed by (seed, subsequence=replica, offset=step)
// → per-replica independent, bitwise reproducible, same realisation in the
// predictor and corrector (Stratonovich).
//
// Requires MICROMAG_CUDA=1.
#pragma once

#include <vector>

#include "micromag/material.hpp"
#include "micromag/types.hpp"

namespace micromag {

// Macrospin configuration. J and T are always per replica (set_J/set_T). The
// material entries Ms, alpha, V, K1, easy and d_free are the DEFAULT value of
// every replica and may be overridden per replica (F2 device variation) with
// set_Ms/set_alpha/set_V/set_K1/set_easy_axis/set_d_free. H_ext, P, Lambda,
// beta, gilbert_form and p stay shared.
struct BatchedMacrospinConfig {
    Real Ms    = 580e3;   // saturation magnetisation [A/m]
    Real alpha = 0.02;    // Gilbert damping
    Real V     = 1e-24;   // cell volume [m³] (thermal + energetics)

    Real K1    = 0.5e6;               // uniaxial anisotropy [J/m³]
    Vec3 easy  = {0, 0, 1};           // easy axis (normalised internally)

    Vec3 H_ext = {0, 0, 0};           // Zeeman field [A/m]

    // Slonczewski STT (J is per-replica; these are shared):
    Real d_free = 1e-9;               // free-layer thickness [m]
    Real P      = 0.5;                // spin polarisation
    Real Lambda = 1.0;                // angular asymmetry (ε = P/2 at Λ=1)
    Real beta   = 0.0;                // field-like ratio (b_J = −β a_J)
    bool gilbert_form = true;         // STT Gilbert->LL with alpha; false = legacy
    Vec3 p      = {0, 0, 1};          // reference-layer polarisation (normalised)
};

class BatchedMacrospinGPU {
public:
    // R replicas, fixed step dt, RNG seed. Initial state m = +easy for all.
    BatchedMacrospinGPU(int R, const BatchedMacrospinConfig& cfg,
                        Real dt, unsigned seed = 12345u);
    ~BatchedMacrospinGPU();

    BatchedMacrospinGPU(const BatchedMacrospinGPU&) = delete;
    BatchedMacrospinGPU& operator=(const BatchedMacrospinGPU&) = delete;

    // Per-replica current density J [A/m²] (length R) and temperature T [K]
    // (length R). Both may be updated between run() calls.
    void set_J(const std::vector<double>& J);
    void set_T(const std::vector<double>& T);

    // --- F2: per-replica material parameters (device-to-device variation) ---
    // Each takes a length-R array (set_easy_axis: flat [R*3], normalised per
    // replica) and replaces the cfg default for every replica. Defaults are
    // the cfg values; an all-equal array reproduces the cfg run BITWISE (the
    // derived coefficients are computed with the same host expressions).
    //   Ms     [A/m]  enters H_ani = 2K1/(mu0 Ms), a_J ∝ 1/(Ms d), thermal σ
    //   K1     [J/m³] uniaxial anisotropy
    //   alpha  [-]    Gilbert damping (precession prefactor, STT Gilbert->LL
    //                 map and thermal σ)
    //   easy   [-]    easy-axis direction (tilt); the STATE is not touched —
    //                 call set_state() if the start should follow the new axis.
    //                 refill() without a state restarts at the replica's axis.
    //   d_free [m]    free-layer thickness in the STT prefactor ONLY
    //   V      [m³]   thermal volume (σ ∝ 1/sqrt(V)). A free-layer thickness
    //                 variation of a macrospin changes BOTH d_free and V
    //                 (V = area·d_free); set both.
    // Validation: Ms, d_free, V > 0; alpha >= 0; |easy| > 0. May be called
    // between run() calls.
    void set_Ms(const std::vector<double>& Ms);
    void set_K1(const std::vector<double>& K1);
    void set_alpha(const std::vector<double>& alpha);
    void set_easy_axis(const std::vector<double>& easy);   // flat [R*3]
    void set_d_free(const std::vector<double>& d_free);
    void set_V(const std::vector<double>& V);

    const std::vector<double>& Ms_r()     const { return Ms_r_; }
    const std::vector<double>& K1_r()     const { return K1_r_; }
    const std::vector<double>& alpha_r()  const { return alpha_r_; }
    const std::vector<double>& easy_r()   const { return easy_r_; }   // [R*3]
    const std::vector<double>& d_free_r() const { return d_r_; }
    const std::vector<double>& V_r()      const { return V_r_; }

    // Philox subsequence offset (default 0): replica r draws from subsequence
    // r + offset (+ rngid·R after refill). A single run (R=1) with offset = r
    // reproduces replica r of an R-replica batch with the same seed (before
    // any refill) — the T>0 R=1-equivalence hook.
    void set_rng_offset(unsigned long long off) { rng_off_ = off; }

    // Overwrite the state: flat [R*3], replica-major m[r*3+c]. Normalised
    // per replica on upload.
    void set_state(const std::vector<double>& m);

    // Advance ALL R replicas by n_steps (one kernel launch per step, zero PCIe).
    void run(int n_steps);

    // Download the state: flat [R*3], m[r*3+c].
    std::vector<double> get_state() const;
    // Convenience: m_z of each replica, length R.
    std::vector<double> get_mz() const;

    // --- Task 2 Phase 2.4: async retire / refill (Task 3 requirement) ---
    // A replica is RETIRED (frozen, no further updates) the step its m_z first
    // crosses a stop threshold. This gives variable-length trials: a Neel-Brown
    // switch-time distribution accumulates as replicas retire and are refilled.
    //   reason 1 = SWITCHED (m_z < mz_switch),  reason 2 = RESET (m_z > mz_reset).
    // Disabled by default (mz_switch=-2, mz_reset=+2 -> never fires).
    void enable_retire(double mz_switch, double mz_reset = 2.0);

    // Per-replica state (length R):
    std::vector<int>  get_active() const;   // 1 = active, 0 = retired
    std::vector<int>  get_reason() const;   // 0 active, else stop code
    std::vector<long> get_stepcount() const;  // active steps taken (= switch step)

    // Refill the given replica slots: reset m to +easy (or `state` [len*3] if
    // given), active=1, step_counter=0, and advance the RNG stream id so the
    // refilled trial draws a FRESH, non-repeating noise sequence.
    void refill(const std::vector<int>& slots,
                const std::vector<double>& state = {});

    // --- F1: rare-event branching (splitting / weighted ensemble) ----------
    // Statistical weight of every slot (host-side, double; default 1). The
    // engine never uses the weights in the dynamics; they are carried with
    // the replica through resample() so that estimators of the form
    // sum_r w_r f(m_r) stay attached to the right trajectory.
    void set_weights(const std::vector<double>& w);
    const std::vector<double>& weights() const { return w_; }

    // Branch / merge / kill replicas in ONE device gather (no PCIe for state).
    // Slot r takes the complete per-replica state of slot src[r] (old index):
    // m, J, T, the F2 material coefficients, active/reason flags and the
    // active-step counter, and receives weight new_w[r]. src[r] = -1 empties
    // the slot (active = 0, reason = 3, weight 0). src must have length R,
    // entries in [-1, R); new_w length R, finite and >= 0.
    //
    // RNG (no stream reuse): the Philox subsequence of slot r is
    // r + rng_offset + rngid[r]*R. A slot that continues its OWN trajectory
    // (src[r] == r) keeps its stream; every other slot (a clone, a moved
    // trajectory or an emptied slot) gets rngid[r] += 1. rngid of a slot only
    // ever increases and distinct slots map to disjoint subsequences, so a
    // (subsequence, counter) pair is never drawn twice in one engine: every
    // clone is driven by a fresh, independent noise stream from this point on.
    // The decision of WHICH slots to clone is the caller's (see
    // micromag.rare_event); unbiasedness requires that it depends only on the
    // present ensemble and that each parent's expected child weight equals
    // its own weight.
    void resample(const std::vector<int>& src, const std::vector<double>& new_w);

    // Per-slot RNG stream ids (test / audit hook).
    std::vector<unsigned> get_rng_ids() const;

    int  R()          const { return R_; }
    long step_index() const { return step_index_; }
    int  num_active() const;   // count of active replicas (D2H)

private:
    void check_len_(const std::vector<double>& v, const char* who) const;
    void upload_params_();   // host per-replica values -> derived SoA on device

    int      R_;
    Real     dt_;
    unsigned seed_;
    long     step_index_ = 0;
    unsigned long long rng_off_ = 0;
    BatchedMacrospinConfig cfg_;

    // F2 host copies of the per-replica values (defaults = cfg)
    std::vector<double> Ms_r_, K1_r_, alpha_r_, easy_r_, d_r_, V_r_;

    // retire/refill config
    bool     retire_on_ = false;
    double   mz_switch_ = -2.0;
    double   mz_reset_  =  2.0;

    // device buffers
    void*  d_m_     = nullptr;   // GReal [R*3]
    void*  d_J_     = nullptr;   // double [R]
    void*  d_T_     = nullptr;   // double [R]
    void*  d_active_= nullptr;   // int    [R]  (1 active, 0 retired)
    void*  d_reason_= nullptr;   // int    [R]  (stop code)
    void*  d_scount_= nullptr;   // long   [R]  (active step counter)
    void*  d_rngid_ = nullptr;   // unsigned [R] (RNG stream id, bumped on refill)
    void*  d_prm_   = nullptr;   // double [kNP*R] derived per-replica coefficients (SoA)

    // F1: statistical weights (host) + lazily allocated gather scratch
    std::vector<double> w_;
    void*  d_src_   = nullptr;   // int [R]
    void*  d_m2_    = nullptr;   // GReal [R*3]   (swapped with d_m_)
    void*  d_J2_    = nullptr;   // double [R]
    void*  d_T2_    = nullptr;   // double [R]
    void*  d_act2_  = nullptr;   // int [R]
    void*  d_rsn2_  = nullptr;   // int [R]
    void*  d_sc2_   = nullptr;   // long long [R]
    void*  d_prm2_  = nullptr;   // double [kNP*R]
};

}  // namespace micromag
