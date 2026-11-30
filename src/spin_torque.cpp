#include "micromag/spin_torque.hpp"
#include "micromag/grid.hpp"

namespace micromag {

// ---------------------------------------------------------------------------
// SlonczewskiSTT
// ---------------------------------------------------------------------------

SlonczewskiSTT::SlonczewskiSTT(Real J, Real P, Real d, Vec3 p, Real beta,
                               Real Lambda)
    : J_(J), P_(P), d_(d), beta_(beta), lambda_(Lambda) {
    Real n = p.norm();
    p_ = (n > 1e-30) ? p / n : Vec3{0, 0, 1};
}

Real SlonczewskiSTT::a_J(Real Ms, Real mdotp) const {
    // base = γ₀ħJ/(e·Ms·d); ε(m·p) = P·Λ²/((Λ²+1)+(Λ²−1)(m·p))  (mumax3 form)
    const Real base = constants::gamma_0 * constants::hbar * J_
                      / (constants::e_charge * Ms * d_);
    const Real lam2 = lambda_ * lambda_;
    const Real eps  = P_ * lam2 / ((lam2 + Real{1}) + (lam2 - Real{1}) * mdotp);
    return base * eps;
}

void SlonczewskiSTT::accumulate(const VectorField3D& m,
                                 const Material& mat,
                                 VectorField3D& dm_out) const {
    const Real base = constants::gamma_0 * constants::hbar * J_
                      / (constants::e_charge * mat.Ms * d_);
    const Real lam2 = lambda_ * lambda_;
    // Gilbert-form T = aJ[m×(m×p)] − β aJ[m×p]; aJ is angle dependent but the
    // Gilbert->LL map is linear, so precompute the two multipliers of aJ.
    const TorqueCoeffs k = gilbert_form_
        ? gilbert_to_ll_mxmxv(Real{1}, -beta_, mat.alpha)
        : TorqueCoeffs{Real{1}, -beta_};

    const Index N = m.size();
    #pragma omp parallel for schedule(static) if(N > 4096)
    for (Index i = 0; i < N; ++i) {
        Vec3 mi      = m[i];
        const Real eps = P_ * lam2 / ((lam2 + Real{1}) + (lam2 - Real{1}) * mi.dot(p_));
        const Real aJ  = base * eps;
        Vec3 mxp     = mi.cross(p_);
        Vec3 mxmxp   = mi.cross(mxp);
        dm_out[i]   += mxmxp * (aJ * k.c1) + mxp * (aJ * k.c2);
    }
}

// ---------------------------------------------------------------------------
// SpinOrbitTorque
// ---------------------------------------------------------------------------

SpinOrbitTorque::SpinOrbitTorque(Real J_c, Real theta_SH, Real d_fm,
                                   Vec3 sigma, Real eta_DL, Real eta_FL)
    : J_c_(J_c), theta_SH_(theta_SH), d_fm_(d_fm),
      eta_DL_(eta_DL), eta_FL_(eta_FL) {
    Real n = sigma.norm();
    sigma_ = (n > 1e-30) ? sigma / n : Vec3{0, 1, 0};
}

Real SpinOrbitTorque::a_SOT(Real Ms) const {
    // a_SOT = γ₀ ħ J_c θ_SH / (2 e Ms d_fm)  [1/s]
    return constants::gamma_0 * constants::hbar * J_c_ * theta_SH_
           / (2.0 * constants::e_charge * Ms * d_fm_);
}

void SpinOrbitTorque::accumulate(const VectorField3D& m,
                                  const Material& mat,
                                  VectorField3D& dm_out) const {
    const Real a = a_SOT(mat.Ms);
    const TorqueCoeffs k = gilbert_form_
        ? gilbert_to_ll_mxmxv(a * eta_DL_, a * eta_FL_, mat.alpha)
        : TorqueCoeffs{a * eta_DL_, a * eta_FL_};

    const Index N = m.size();
    #pragma omp parallel for schedule(static) if(N > 4096)
    for (Index i = 0; i < N; ++i) {
        Vec3 mi      = m[i];
        Vec3 mxs     = mi.cross(sigma_);
        Vec3 mxmxs   = mi.cross(mxs);
        dm_out[i]   += mxmxs * k.c1 + mxs * k.c2;
    }
}

// ---------------------------------------------------------------------------
// ZhangLiSTT
// ---------------------------------------------------------------------------

ZhangLiSTT::ZhangLiSTT(Vec3 J, Real P, Real xi)
    : J_(J), P_(P), xi_(xi) {}

Real ZhangLiSTT::u(Real Ms) const {
    // u = P μ_B |J| / (e Ms)  [m/s]
    // |J| is the scalar magnitude of the current density vector
    const Real Jmag = J_.norm();
    Real u_val = P_ * constants::mu_B * Jmag / (constants::e_charge * Ms);
    if (thiaville_u_) u_val /= (Real{1} + xi_ * xi_);   // mumax3 convention
    return u_val;
}

void ZhangLiSTT::accumulate(const VectorField3D& m,
                              const Material& mat,
                              VectorField3D& dm_out) const {
    const Real u_val = u(mat.Ms);
    if (u_val == 0.0) return;

    const StructuredGrid& g = m.grid();
    const Index nx = g.nx(), ny = g.ny(), nz = g.nz();
    // (j.grad)m needs dm/dz: not generalised to non-uniform layer thickness.
    const Real  dz = g.require_uniform_z("ZhangLiSTT");
    const Real  dx = g.dx(), dy = g.dy();
    // Unit current direction
    const Real Jmag = J_.norm();
    if (Jmag < 1e-30) return;
    const Vec3 Jhat = J_ / Jmag;
    // Gilbert-form T = u[X − ξ m×X], X = (ĵ·∇)m  ->  LL coefficients.
    const TorqueCoeffs k = gilbert_form_
        ? gilbert_to_ll_zhangli(u_val, -xi_ * u_val, mat.alpha)
        : TorqueCoeffs{u_val, -xi_ * u_val};

    // Compute (ĵ·∇)m  at each cell via finite differences (Neumann BC)
    // Then add u*(grad_m - xi*m×grad_m) to dm_out

    const Index Ntot = nx * ny * nz;
    #pragma omp parallel for schedule(static) if(Ntot > 4096)
    for (Index idx = 0; idx < Ntot; ++idx) {
        const Index ix   = idx % nx;
        const Index trow = idx / nx;
        const Index iy   = trow % ny;
        const Index iz   = trow / ny;
        Vec3 mi = m[idx];

        // ∂m/∂x
        Vec3 dm_dx;
        if (Jhat.x != 0.0) {
            if (ix == 0)      dm_dx = (m[g.linear_index(1,  iy, iz)] - m[g.linear_index(0, iy, iz)]) / dx;
            else if (ix == nx-1) dm_dx = (m[g.linear_index(nx-1, iy, iz)] - m[g.linear_index(nx-2, iy, iz)]) / dx;
            else               dm_dx = (m[g.linear_index(ix+1, iy, iz)] - m[g.linear_index(ix-1, iy, iz)]) / (2.0*dx);
        }

        // ∂m/∂y
        Vec3 dm_dy;
        if (Jhat.y != 0.0) {
            if (iy == 0)      dm_dy = (m[g.linear_index(ix, 1,  iz)] - m[g.linear_index(ix, 0, iz)]) / dy;
            else if (iy == ny-1) dm_dy = (m[g.linear_index(ix, ny-1, iz)] - m[g.linear_index(ix, ny-2, iz)]) / dy;
            else               dm_dy = (m[g.linear_index(ix, iy+1, iz)] - m[g.linear_index(ix, iy-1, iz)]) / (2.0*dy);
        }

        // ∂m/∂z
        Vec3 dm_dz;
        if (Jhat.z != 0.0) {
            if (iz == 0)      dm_dz = (m[g.linear_index(ix, iy, 1   )] - m[g.linear_index(ix, iy, 0)]) / dz;
            else if (iz == nz-1) dm_dz = (m[g.linear_index(ix, iy, nz-1)] - m[g.linear_index(ix, iy, nz-2)]) / dz;
            else               dm_dz = (m[g.linear_index(ix, iy, iz+1)] - m[g.linear_index(ix, iy, iz-1)]) / (2.0*dz);
        }

        // (ĵ·∇)m = Jhat.x * ∂m/∂x + Jhat.y * ∂m/∂y + Jhat.z * ∂m/∂z
        Vec3 grad_m = dm_dx * Jhat.x + dm_dy * Jhat.y + dm_dz * Jhat.z;

        // LL contribution c_a·X + c_n·m×X (see header). In the Gilbert path the
        // adiabatic X is written −m×(m×X) as in mumax3, which drops the O(dx²)
        // component of the discrete gradient parallel to m.
        const Vec3 mxX = mi.cross(grad_m);
        const Vec3 Xperp = gilbert_form_ ? (mi.cross(mxX) * Real{-1}) : grad_m;
        dm_out[idx] += Xperp * k.c1 + mxX * k.c2;
    }
}

// ---------------------------------------------------------------------------
// SpinTorqueSum
// ---------------------------------------------------------------------------

void SpinTorqueSum::add(std::shared_ptr<ISpinTorque> term) {
    if (term) terms_.push_back(std::move(term));
}

void SpinTorqueSum::accumulate(const VectorField3D& m, const Material& mat,
                                VectorField3D& dm_out) const {
    for (const auto& t : terms_)
        t->accumulate(m, mat, dm_out);
}

}  // namespace micromag
