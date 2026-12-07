// Gilbert -> Landau-Lifshitz conversion of spin torques (fix 2026-11).
//
// The Slonczewski, spin-orbit and Zhang-Li torques are Gilbert-form torques;
// the LL right-hand side must receive (T + α m×T)/(1+α²). These tests check
//  (1) the per-cell torque against the mumax3 kernels written out literally
//      (addzhanglitorque2.cu, addslonczewskitorque2.cu), and
//  (2) two exact 1-D domain-wall results that do not depend on any code:
//      for an axially symmetric wall (exchange + uniaxial along z, no demag)
//      the Gilbert-LLG + Zhang-Li solution is a rigid translation at
//          v = u (1 + αβ) / (1 + α²)
//      (Thiaville et al., EPL 69, 990 (2005)); in particular v = u at β = α.
//      The pre-fix code gave v = u for every β, so the β = 0 case fails it.
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <memory>

#include "micromag/anisotropy.hpp"
#include "micromag/effective_field.hpp"
#include "micromag/exchange.hpp"
#include "micromag/field.hpp"
#include "micromag/grid.hpp"
#include "micromag/integrator.hpp"
#include "micromag/material.hpp"
#include "micromag/spin_torque.hpp"
#include "micromag/types.hpp"

using namespace micromag;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

Real max_abs_diff(const Vec3& a, const Vec3& b) {
    return std::max({std::abs(a.x - b.x), std::abs(a.y - b.y), std::abs(a.z - b.z)});
}

Real vmax(const Vec3& a) {
    return std::max({std::abs(a.x), std::abs(a.y), std::abs(a.z)});
}

// Néel-type 1-D wall profile along x, centred at x0, width Δ.
void set_wall(VectorField3D& m, Real x0, Real delta) {
    const auto& g = m.grid();
    for (Index i = 0; i < g.nx(); ++i) {
        const Real x = (Real(i) + Real{0.5}) * g.dx();
        const Real th = Real{2} * std::atan(std::exp((x - x0) / delta));
        m.at(i, 0, 0) = Vec3{std::sin(th), 0, std::cos(th)};
    }
}

// Wall centre from the m_z integral (m_z = +1 left, −1 right, Neumann ends).
Real wall_centre(const VectorField3D& m) {
    const auto& g = m.grid();
    Real s = 0;
    for (Index i = 0; i < g.nx(); ++i) s += m.at(i, 0, 0).z * g.dx();
    const Real L = Real(g.nx()) * g.dx();
    return (s + L) / Real{2};
}

Real wall_velocity(Real alpha, Real xi, Real u_target) {
    StructuredGrid g(400, 1, 1, 1e-9, 1e-9, 1e-9);
    Material mat;
    mat.Ms = 8e5;
    mat.A_exchange = 1e-11;
    mat.K_uniaxial = 1e5;          // Δ = sqrt(A/K) = 10 nm
    mat.easy_axis = {0, 0, 1};
    mat.alpha = alpha;

    VectorField3D m(g);
    set_wall(m, 250e-9, 10e-9);

    EffectiveFieldSum heff;
    heff.add(std::make_shared<ExchangeField>());
    heff.add(std::make_shared<UniaxialAnisotropyField>());

    // P = 1, u = μ_B J /(e Ms)  →  J for the requested u (CS convention).
    const Real J = u_target * constants::e_charge * mat.Ms / constants::mu_B;
    auto zl = std::make_shared<ZhangLiSTT>(Vec3{J, 0, 0}, Real{1}, xi);
    REQUIRE_THAT(zl->u(mat.Ms), WithinRel(u_target, 1e-12));
    SpinTorqueSum stt;
    stt.add(zl);

    RK45Integrator::Options o;
    o.rtol = 1e-7; o.atol = 1e-9; o.dt_max = 2e-13;
    RK45Integrator rk(o);

    const Real x_start = wall_centre(m);
    const Real t_end = 0.5e-9;
    Real t = 0;
    while (t < t_end) t += rk.step(m, mat, heff, &stt);
    return std::abs(wall_centre(m) - x_start) / t;
}

}  // namespace

TEST_CASE("Zhang-Li: per-cell torque equals mumax3 addzhanglitorque2", "[stt][zhangli]") {
    StructuredGrid g(64, 1, 1, 1e-9, 1e-9, 1e-9);
    VectorField3D m(g), dm(g);
    set_wall(m, 32e-9, 5e-9);
    for (Index i = 0; i < g.nx(); ++i) {           // tilt out of the xz plane
        Vec3 v = m.at(i, 0, 0); v.y = Real{0.3} * v.x;
        m.at(i, 0, 0) = v / v.norm();
    }
    Material mat; mat.Ms = 8e5;

    for (Real alpha : {Real{0.02}, Real{0.1}, Real{0.3}}) {
        for (Real xi : {Real{0}, Real{0.05}, alpha, Real{0.5}}) {
            mat.alpha = alpha;
            dm.set_uniform(Vec3{0, 0, 0});
            ZhangLiSTT zl(Vec3{1e12, 0, 0}, Real{0.6}, xi);
            zl.accumulate(m, mat, dm);
            const Real u = zl.u(mat.Ms);
            const Real gfac = Real{1} / (Real{1} + alpha * alpha);
            for (Index i = 1; i + 1 < g.nx(); ++i) {
                const Vec3 mi = m.at(i, 0, 0);
                const Vec3 h = (m.at(i + 1, 0, 0) - m.at(i - 1, 0, 0)) * (u / (2 * g.dx()));
                // mumax3: −g[(1+ξα) m×(m×h) + (ξ−α) m×h], with h = u(ĵ·∇)m
                const Vec3 ref = (mi.cross(mi.cross(h)) * (1 + xi * alpha)
                                  + mi.cross(h) * (xi - alpha)) * (-gfac);
                const Vec3 got = dm.at(i, 0, 0);
                REQUIRE(max_abs_diff(got, ref) <= 1e-9 * vmax(h) + 1e-3);
            }
        }
    }
}

TEST_CASE("Zhang-Li: xi = alpha gives the pure advective torque u(j.grad)m", "[stt][zhangli]") {
    StructuredGrid g(32, 1, 1, 1e-9, 1e-9, 1e-9);
    VectorField3D m(g), dm(g);
    set_wall(m, 16e-9, 4e-9);
    Material mat; mat.alpha = 0.3;
    ZhangLiSTT zl(Vec3{1e12, 0, 0}, Real{1}, mat.alpha);
    zl.accumulate(m, mat, dm);
    const Real u = zl.u(mat.Ms);
    for (Index i = 1; i + 1 < g.nx(); ++i) {
        const Vec3 mi = m.at(i, 0, 0);
        const Vec3 X = (m.at(i + 1, 0, 0) - m.at(i - 1, 0, 0)) / (2 * g.dx());
        const Vec3 Xperp = mi.cross(mi.cross(X)) * Real{-1};   // component ⊥ m
        REQUIRE(max_abs_diff(dm.at(i, 0, 0), Xperp * u) <= 1e-12 * u * vmax(X) + 1e-6);
    }
}

TEST_CASE("Slonczewski / SOT: per-cell torque equals mumax3 addslonczewskitorque2", "[stt][sot]") {
    StructuredGrid g = StructuredGrid(1, 1, 1, 2e-9, 2e-9, 2e-9);
    VectorField3D m(g), dm(g);
    const Vec3 mi = Vec3{0.3, -0.4, 0.866} / Vec3{0.3, -0.4, 0.866}.norm();
    m.set_uniform(mi);
    const Vec3 p{0, 0, 1};
    Material mat = Material::cobalt();

    for (Real alpha : {Real{0.01}, Real{0.2}}) {
        for (Real beta : {Real{0}, Real{0.3}}) {
            mat.alpha = alpha;
            const Real gfac = Real{1} / (Real{1} + alpha * alpha);

            // Slonczewski. CS Gilbert torque T = aJ m×(m×p) − β aJ m×p equals the
            // mumax3 Gilbert torque A m×(p×m) + B p×m with A = −aJ, B = β aJ.
            dm.set_uniform(Vec3{0, 0, 0});
            SlonczewskiSTT stt(1e11, 0.5, 2e-9, p, beta, /*Lambda=*/2.0);
            stt.accumulate(m, mat, dm);
            // Magnitude built independently from mumax3 slonczewski2.cu:
            // beta_mx = (ħ/e)·J/(d·Ms) [T], ε = P Λ²/((Λ²+1)+(Λ²−1) m·p), ×γ₀.
            const Real lam2 = Real{4};
            const Real eps_mx = Real{0.5} * lam2 / ((lam2 + 1) + (lam2 - 1) * mi.dot(p));
            const Real aJ = constants::gamma_0 * (constants::hbar / constants::e_charge)
                          * Real{1e11} / (Real{2e-9} * mat.Ms) * eps_mx;
            REQUIRE(std::abs(stt.a_J(mat.Ms, mi.dot(p)) - aJ) <= 1e-12 * std::abs(aJ));
            const Real A = -aJ, B = beta * aJ;
            const Vec3 pxm = p.cross(mi), mxpxm = mi.cross(pxm);
            const Vec3 ref = mxpxm * (gfac * (A + alpha * B)) + pxm * (gfac * (B - alpha * A));
            REQUIRE(max_abs_diff(dm.at(0, 0, 0), ref) <= 1e-12 * std::abs(aJ));

            // SOT with σ: same algebra, DL ↔ a·η_DL, FL ↔ a·η_FL.
            dm.set_uniform(Vec3{0, 0, 0});
            SpinOrbitTorque sot(1e11, 0.1, 2e-9, Vec3{0, 1, 0}, 1.0, beta);
            sot.accumulate(m, mat, dm);
            const Real a = sot.a_SOT(mat.Ms);
            const Vec3 s{0, 1, 0};
            const Real As = -a, Bs = -a * beta;   // T = a m×(m×σ) + aβ m×σ
            const Vec3 sxm = s.cross(mi), mxsxm = mi.cross(sxm);
            const Vec3 ref2 = mxsxm * (gfac * (As + alpha * Bs)) + sxm * (gfac * (Bs - alpha * As));
            REQUIRE(max_abs_diff(dm.at(0, 0, 0), ref2) <= 1e-12 * std::abs(a));
        }
    }
}

TEST_CASE("gilbert_form(false) reproduces the legacy unconverted torque", "[stt][zhangli]") {
    StructuredGrid g(16, 1, 1, 1e-9, 1e-9, 1e-9);
    VectorField3D m(g), dm(g);
    set_wall(m, 8e-9, 3e-9);
    Material mat; mat.alpha = 0.3;
    ZhangLiSTT zl(Vec3{1e12, 0, 0}, Real{1}, Real{0.1});
    zl.set_gilbert_form(false);
    zl.accumulate(m, mat, dm);
    const Real u = zl.u(mat.Ms);
    for (Index i = 1; i + 1 < g.nx(); ++i) {
        const Vec3 mi = m.at(i, 0, 0);
        const Vec3 X = (m.at(i + 1, 0, 0) - m.at(i - 1, 0, 0)) / (2 * g.dx());
        const Vec3 legacy = (X - mi.cross(X) * Real{0.1}) * u;
        REQUIRE(max_abs_diff(dm.at(i, 0, 0), legacy) <= 1e-12 * u * vmax(X) + 1e-6);
    }
}

TEST_CASE("Zhang-Li 1-D wall: v = u at xi = alpha (exact)", "[stt][zhangli][integrator]") {
    const Real u = 100.0;
    const Real v = wall_velocity(/*alpha=*/0.3, /*xi=*/0.3, u);
    REQUIRE_THAT(v, WithinRel(u, 0.01));
}

TEST_CASE("Zhang-Li 1-D wall: v = u/(1+alpha^2) at xi = 0 (precessional, exact)",
          "[stt][zhangli][integrator]") {
    const Real u = 100.0, alpha = 0.3;
    const Real v = wall_velocity(alpha, /*xi=*/0.0, u);
    REQUIRE_THAT(v, WithinRel(u / (1 + alpha * alpha), 0.01));   // 91.7 m/s; legacy gave 100
}
