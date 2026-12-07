#pragma once
// relax_stability.hpp — explicit-Euler stability limit for the damping-only
// relaxers (CPU relax(), GPU RelaxGPU::run()).
//
// The relaxers integrate dm/dt = -γ'α μ0 m×(m×H) with a FIXED forward-Euler
// step. Linearised about an equilibrium, a field H = -κ δm gives the update
// factor (1 - γ'α μ0 κ dt), so the step is stable only for
//     dt < 2 / (γ'α μ0 κ_max).
// κ_max is dominated by the exchange stiffness at the grid Nyquist mode,
//     κ_ex = (2A/μ0Ms) Σ_d 4/Δ_d²   (sum over axes with more than one cell),
// plus the anisotropy field 2|K|/μ0Ms and the demag scale Ms. Other fields
// (DMI, cubic, surface anisotropy, …) are not visible here, so the default
// cap keeps a factor-2 margin below the Euler limit.
//
// Above the limit the relaxation does not converge: m keeps being
// renormalised, the max torque stays ~κ (e.g. 3e7 A/m on a 2 nm Co/Pt grid at
// dt = 1 ps), and the state returned at max_steps is round-off driven — its
// topological charge changes with any perturbation of the field evaluation.
#include <algorithm>
#include <cmath>

#include "grid.hpp"
#include "material.hpp"
#include "types.hpp"

namespace micromag {

// Largest fixed step [s] that keeps the damping-only Euler relaxation stable
// with a factor-2 margin (i.e. half the linear Euler limit). Returns +inf when
// no estimate is possible (Ms <= 0), so min(dt, relax_stable_dt(..)) is a no-op.
inline double relax_stable_dt(const StructuredGrid& g, const Material& mat,
                              double alpha_relax) {
    const double Ms = static_cast<double>(mat.Ms);
    if (!(Ms > 0.0) || !(alpha_relax > 0.0))
        return HUGE_VAL;
    const double mu0Ms = constants::mu_0 * Ms;
    double inv_d2 = 0.0;
    if (g.nx() > 1) inv_d2 += 4.0 / (static_cast<double>(g.dx()) * g.dx());
    if (g.ny() > 1) inv_d2 += 4.0 / (static_cast<double>(g.dy()) * g.dy());
    if (g.nz() > 1) {
        double dzmin = HUGE_VAL;
        for (Index k = 0; k < g.nz(); ++k)
            dzmin = std::min(dzmin, static_cast<double>(g.dz(k)));
        inv_d2 += 4.0 / (dzmin * dzmin);
    }
    const double kappa = 2.0 * std::fabs(static_cast<double>(mat.A_exchange)) / mu0Ms * inv_d2
                       + 2.0 * std::fabs(static_cast<double>(mat.K_uniaxial)) / mu0Ms
                       + Ms;
    const double gp_alpha = constants::gamma_0 * constants::mu_0 * alpha_relax
                            / (1.0 + alpha_relax * alpha_relax);
    return 1.0 / (gp_alpha * kappa);   // = 0.5 × Euler limit 2/(γ'αμ0κ)
}

} // namespace micromag
