#pragma once

// rk45_integrator_gpu.hpp — GPU Dormand-Prince adaptive integrator (DOPRI5/FSAL)
//
// Adaptive-step LLG integration on GPU.  The error estimation and step-size
// control run on the CPU; all H_eff evaluations and stage arithmetic run on GPU.
//
// Algorithm: DOPRI5 (Dormand-Prince) with FSAL (First Same As Last).
//   7 stages per trial step; on acceptance k7 = f(m5) is reused as k1
//   of the next step, reducing effective evaluations to 6/step.
//   Step-size adjusted with PI controller: h_new = h * clip(fac, fac_min, fac_max)
//   where fac = safety * (1/err_norm)^(1/5).
//
// One D2H copy per trial step (single double — error norm scalar).
// Zero PCIe overhead otherwise.
//
// OPERATOR CHOICE: a *real* LLG integrator (full precession + Gilbert damping
// from Material::alpha) with adaptive step control — the preferred tool for a
// physically faithful relaxation to a (meta)stable state, especially at low
// damping, since it takes the fewest steps. step() returns the dt it actually
// took, so integrate for a fixed physical time with:
//     t = 0; while (t < T) t += integ.step(mat, demag, fields);
// This is the correct way to ask "does this texture survive?" — unlike
// RelaxGPU (precession-free, ignores mat.alpha) or MinimizeGPU (pins the seed).
// See docs/USER_GUIDE.md §4.4 and the showcase phase-diagram case study.
//
// Requires MICROMAG_CUDA=1.

#ifdef MICROMAG_CUDA

#include "demag_gpu.hpp"
#include "demag_gpu_iface.hpp"
#include "effective_field_gpu_iface.hpp"
#include "exchange_gpu.hpp"
#include "field_kernels_gpu.hpp"
#include "gpu_real.hpp"
#include "gpu_state.hpp"
#include "material.hpp"
#include "spin_torque_gpu.hpp"
#include "types.hpp"

namespace micromag {

// Hoisted to namespace scope so `Options opts = {}` default arguments below do
// not trip a GCC bug (a nested aggregate with default member initializers used
// as an in-class default argument). The in-class `using` keeps RK45IntegratorGPU::Options.
struct RK45IntegratorGPUOptions {
    Real rtol    = 1e-4;
    Real atol    = 1e-6;
    Real dt_init = 5e-14;
    Real dt_min  = 1e-16;
    Real dt_max  = 1e-11;
    Real safety  = 0.9;
    Real fac_min = 0.2;
    Real fac_max = 5.0;
};

class RK45IntegratorGPU {
public:
    using Options = RK45IntegratorGPUOptions;

    explicit RK45IntegratorGPU(const StructuredGrid& grid, Options opts = {});
    ~RK45IntegratorGPU();

    RK45IntegratorGPU(const RK45IntegratorGPU&)            = delete;
    RK45IntegratorGPU& operator=(const RK45IntegratorGPU&) = delete;

    void upload(const VectorField3D& m)        { state_.upload(m); k1_valid_ = false; }
    void download(VectorField3D& m) const      { state_.download(m); }

    // One adaptive DOPRI5 step.  Returns the dt actually taken.
    // demag may be DemagFieldGPU (open BC) or DemagFieldPeriodicGPU (periodic BC).
    Real step(const Material&               mat,
              IDemagGPU&                    demag,
              ExchangeFieldGPU&             exch,
              ZeemanFieldGPU&               zeeman,
              UniaxialAnisotropyFieldGPU*   aniso = nullptr);

    // Flexible overload: demag + arbitrary FieldSumGPU.
    Real step(const Material& mat, IDemagGPU& demag, FieldSumGPU& extra_fields);

    // FieldSumGPU + spin torques.
    Real step(const Material& mat, IDemagGPU& demag,
              FieldSumGPU& extra_fields, SpinTorqueSumGPU& torques);

    Real dt() const         { return dt_; }
    Real dt_current() const { return dt_; }
    // Trial size of the next step, e.g. to land exactly on an end time:
    //     if (t + integ.dt_current() > T) integ.set_dt(T - t);
    void set_dt(Real dt);
    int  n_accepted() const { return n_accepted_; }
    int  n_rejected() const { return n_rejected_; }

    // Maximum misalignment angle between adjacent spins (degrees).
    // Computed entirely on GPU — only 1 double transferred D2H per call.
    double max_angle_gpu() const { return state_.max_angle_gpu(); }

private:
    GPUMagState state_;
    Options     opts_;
    Real        dt_;
    bool        k1_valid_ = false;

    // What the stored k1 (FSAL) was computed with. If a field, a torque or the
    // material changed between steps (e.g. a time-dependent Zeeman field), k1
    // belongs to the old right-hand side and must be recomputed.
    unsigned long long k1_rev_ = 0;
    Material           k1_mat_{};
    bool k1_usable(const Material& mat, unsigned long long rev);

    // ki slopes [3×N], owned by this integrator (not GPUMagState)
    // P11: GReal* to match GPU buffer type (float or double per MICROMAG_FLOAT32).
    GReal* d_k1_ = nullptr;
    GReal* d_k2_ = nullptr;
    GReal* d_k3_ = nullptr;
    GReal* d_k4_ = nullptr;
    GReal* d_k5_ = nullptr;
    GReal* d_k6_ = nullptr;
    GReal* d_k7_ = nullptr;   // FSAL: f(m5) → k1 of next step

    GReal*  d_m5_      = nullptr;   // 5th-order candidate solution [3×N]
    GReal*  d_err_     = nullptr;   // error estimate [3×N]
    double* d_err_sum_ = nullptr;   // single double on device (error norm stays double)
    GReal*  d_m_stage_ = nullptr;   // intermediate m for stage evaluations [3×N]

    int n_accepted_ = 0;
    int n_rejected_ = 0;

    void alloc_scratch(size_t N);

    // Compute H_eff(d_m_in) + LLG torque → d_ki_out (fixed-field overload).
    void eval_ki(const Material& mat,
                 IDemagGPU& demag, ExchangeFieldGPU& exch,
                 ZeemanFieldGPU& zeeman, UniaxialAnisotropyFieldGPU* aniso,
                 const GReal* d_m_in, GReal* d_ki_out);

    // Compute H_eff(d_m_in) + LLG torque → d_ki_out (FieldSumGPU overload).
    // Optional torques are added to d_ki_out after LLG torque.
    void eval_ki(const Material& mat, IDemagGPU& demag, FieldSumGPU& extra_fields,
                 const GReal* d_m_in, GReal* d_ki_out,
                 SpinTorqueSumGPU* torques = nullptr);
};

}  // namespace micromag

#endif // MICROMAG_CUDA
