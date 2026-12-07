#pragma once
// minimize_bb.hpp — shared pieces of the Barzilai–Borwein (BB) steepest-descent
// energy minimiser (mumax3 Minimize() algorithm; Exl et al., J. Appl. Phys.
// 115, 17D118 (2014)). Used by the CPU reference minimize_bb() (solver.hpp)
// and the GPU MinimizeBBGPU (relax_gpu.hpp), so both follow exactly the same
// step-size and stopping logic.
//
// ALGORITHM (one step; identical on CPU and GPU)
//   k  = -m×(m×H_eff)                 precession-free torque [A/m]
//                                     (k = 0 in cells with Ms = 0 / masked)
//   m  = ((4 - h²|k|²) m0 + 4 h k) / (4 + h²|k|²),  then normalise (Cayley)
//   H_eff(m), k(m)                    ONE field evaluation per step
//   dm = m - m0,  dk = k0 - k         (dk sign as in mumax3: "reversed due to
//                                      LLNoPrecess sign" — with k = descent
//                                      direction, dk is the gradient change)
//   step s even (0, 2, ...): h = (dm·dm)/(dm·dk)    (BB1)
//   step s odd  (1, 3, ...): h = (dm·dk)/(dk·dk)    (BB2)
//   denominator == 0       : h = h_init (mumax3: 1e-4 T⁻¹)
//   stop when at least `samples` steps were taken and the largest per-cell
//   |dm| over the last `samples` steps is <= stop_max_dm (mumax3 runs
//   "while count < samples || max > stop").
//
// UNITS. Claude-SD torques are in A/m (m×H), mumax3 torques in T (m×B), so the
// BB step h has units m/A here and 1/T in mumax3: h[m/A] = μ0 · h[1/T]. The
// default h_init = μ0·1e-4 m/A is therefore mumax3's 1e-4 T⁻¹. BB1/BB2 are
// ratios of dot products and carry their own units, so only h_init needs the
// conversion. stop_max_dm is dimensionless and identical to mumax3's
// MinimizerStop.
//
// DIFFERENCES FROM mumax3 (all at round-off level or bookkeeping):
//   * BB1/BB2 parity uses the LOCAL step index of this run (step 0 = BB1);
//     mumax3 uses the global NSteps counter, whose parity depends on how many
//     solver steps ran before Minimize().
//   * The Cayley update is normalised inside the update kernel (before the new
//     torque is evaluated); mumax3 normalises at the end of the step. The
//     Cayley map preserves |m| exactly when k ⊥ m, so this is round-off.
//   * All dot products and maxima are accumulated in double precision (also in
//     the float32 GPU build); mumax3 accumulates in float32.
//   * h is kept in double (mumax3 stores it as float32).
//   * No energy is computed and there is no line search: the iteration is
//     NON-MONOTONE in energy. Start it near equilibrium (relax first when the
//     state is far from equilibrium, e.g. right after a large field change).

#include <algorithm>
#include <cmath>
#include <vector>

#include "types.hpp"

namespace micromag {

// mumax3 default initial BB step 1e-4 T⁻¹, converted to Claude-SD's A/m torque.
inline constexpr double bb_default_h_init = constants::mu_0 * 1e-4;   // [m/A]

// One record per BB step (optional history, for diagnostics/validation).
struct MinimizeBBStep {
    double h_used     = 0.0;  // BB step h [m/A] used for this step's update
    double max_dm     = 0.0;  // max over cells of |m - m0|
    double dmdm       = 0.0;  // Σ dm·dm
    double dmdk       = 0.0;  // Σ dm·dk
    double dkdk       = 0.0;  // Σ dk·dk
    double max_torque = 0.0;  // max |m×H| [A/m] after the step
};

// Host-side BB step-size + stopping controller (shared by CPU and GPU).
class BBStepControl {
public:
    BBStepControl(int samples, double stop_max_dm, double h_init)
        : ring_(static_cast<std::size_t>(samples > 0 ? samples : 1), 0.0),
          stop_(stop_max_dm), h_init_(h_init), h_(h_init) {}

    // Step size to use for the next update.
    double h() const { return h_; }

    // Feed the reductions of step `step` (0-based local index). Sets the next
    // h (BB1 on even steps, BB2 on odd steps) and returns true when converged.
    bool update(int step, double dmdm, double dmdk, double dkdk, double max_dm) {
        ring_[tail_] = max_dm;
        tail_ = (tail_ + 1) % ring_.size();
        if (count_ < ring_.size()) ++count_;
        last_dm_ = max_dm;

        double nom, div;
        if (step % 2 == 0) { nom = dmdm; div = dmdk; }   // BB1
        else               { nom = dmdk; div = dkdk; }   // BB2
        h_ = (div != 0.0) ? nom / div : h_init_;
        return converged();
    }

    // Largest max|dm| over the sample window (mumax3 reports this as LastErr).
    double window_max() const {
        double mx = 0.0;
        for (std::size_t i = 0; i < count_; ++i) mx = std::max(mx, ring_[i]);
        return mx;
    }
    double last_max_dm() const { return last_dm_; }
    bool converged() const {
        return count_ >= ring_.size() && window_max() <= stop_;
    }

private:
    std::vector<double> ring_;
    std::size_t tail_  = 0;
    std::size_t count_ = 0;
    double stop_;
    double h_init_;
    double h_;
    double last_dm_ = 0.0;
};

}  // namespace micromag
