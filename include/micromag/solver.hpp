#pragma once

#include "field.hpp"
#include "material.hpp"
#include "effective_field.hpp"
#include "spin_torque.hpp"
#include "minimize_bb.hpp"

#include <vector>

// Forward declarations
namespace micromag { class MaterialField3D; }

namespace micromag {

// ---------------------------------------------------------------------------
// max_torque  — max over all cells of |m × H_eff| [A/m]
//
// This is the precession-rate proxy used as a convergence criterion for
// Relax().  When max_torque < threshold, the system is at a local energy
// minimum.
// ---------------------------------------------------------------------------
Real max_torque(const VectorField3D& m,
                const Material& mat,
                const EffectiveFieldSum& heff);

// ---------------------------------------------------------------------------
// relax()  — energy minimisation via damping-only LLG
//
// Equivalent to mumax3 Relax(): runs LLG with precession disabled
// (DoPrecess = false) using a high effective damping (alpha_relax = 1.0)
// until max |m × H_eff| drops below `threshold` [A/m].
//
// Uses fixed-step Euler in the damping-only direction:
//   dm = -γ'αμ₀ m×(m×H) dt   (no precession term)
//
// Returns the number of steps taken.  Throws if max_steps is reached
// without convergence.
// ---------------------------------------------------------------------------
struct RelaxOptions {
    Real alpha_relax = 1.0;         // effective alpha during relaxation
    Real threshold   = 1.0;         // |m×H|_max [A/m], ~1 A/m ≈ mumax3 default
    Real dt          = 1e-12;       // fixed step [s]  (larger ok since no precession)
    int  max_steps   = 500'000;     // bail-out guard
    bool throw_on_max_steps = false;// if false: silently return when max_steps hit
    bool limit_dt    = true;        // cap dt at relax_stable_dt() (relax_stability.hpp);
                                    // false = use dt as given (v1.1.0 and earlier)
};

int relax(VectorField3D& m,
          const Material& mat,
          const EffectiveFieldSum& heff,
          RelaxOptions opts = {},
          const MaterialField3D* matf  = nullptr,
          const SpinTorqueSum*   stt   = nullptr);

// ---------------------------------------------------------------------------
// minimize()  — steepest-descent energy minimisation with an energy line search
//
// Moves m along the steepest energy-descent direction (the damping-like torque
// direction) with an Euler step, then accepts the move only if the energy
// decreases (backtracking line search: dt×1.2 on success, dt×0.5 on failure).
// Monotone in energy. NOTE: this is NOT the mumax3 Minimize() algorithm —
// mumax3 Minimize() is the Barzilai–Borwein steepest descent implemented by
// minimize_bb() below.
//
// Converges when max |m × H_eff| < threshold [A/m].
// Returns the number of steps taken.
// ---------------------------------------------------------------------------
struct MinimizeOptions {
    Real threshold   = 1.0;         // |m×H|_max [A/m]
    Real dt_init     = 1e-12;       // initial trial step [s]
    Real dt_max      = 1e-10;       // maximum step
    Real dt_min      = 1e-17;       // minimum step
    int  max_steps   = 200'000;
    bool throw_on_max_steps = false;
};

int minimize(VectorField3D& m,
             const Material& mat,
             const EffectiveFieldSum& heff,
             MinimizeOptions opts     = {},
             const MaterialField3D*  matf = nullptr);

// ---------------------------------------------------------------------------
// minimize_bb()  — Barzilai–Borwein steepest descent (mumax3 Minimize())
//
// CPU float64 reference of MinimizeBBGPU. Algorithm, units and the (round-off
// level) differences from mumax3 are documented in minimize_bb.hpp. One field
// evaluation per step, no energy evaluation, non-monotone. Stops when the
// largest per-cell |Δm| over the last `samples` steps is <= stop_max_dm.
//
// Cells with matf->Ms(i) == 0 (and cells with m = 0, e.g. outside a geometry
// mask) receive zero torque, are never moved and are excluded from the
// reductions (mumax3: "no torque to Msat==0 cells").
// ---------------------------------------------------------------------------
struct MinimizeBBOptions {
    Real stop_max_dm   = 1e-6;                // mumax3 MinimizerStop
    int  samples       = 10;                  // mumax3 MinimizerSamples
    Real h_init        = bb_default_h_init;   // [m/A] = μ0 · 1e-4 T⁻¹
    int  max_steps     = 10'000'000;
    Real wall_clock_s  = -1.0;                // <0 off; 0 = take no step (mumax3)
    bool throw_on_max_steps = false;
    bool record_history     = false;          // fill MinimizeBBResult::history
};

struct MinimizeBBResult {
    int    steps        = 0;      // number of BB updates taken
    bool   converged    = false;  // stop criterion met (not max_steps/wall clock)
    double last_max_dm  = 0.0;    // max|Δm| of the last step
    double window_max_dm= 0.0;    // max|Δm| over the last `samples` steps
    double max_torque   = 0.0;    // final max|m×H| [A/m]
    double last_h       = 0.0;    // BB step that the next step would use [m/A]
    std::vector<MinimizeBBStep> history;   // only if opts.record_history
};

MinimizeBBResult minimize_bb(VectorField3D& m,
                             const Material& mat,
                             const EffectiveFieldSum& heff,
                             MinimizeBBOptions opts = {},
                             const MaterialField3D* matf = nullptr);

}  // namespace micromag
