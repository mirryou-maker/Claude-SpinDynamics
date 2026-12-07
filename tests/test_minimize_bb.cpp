// test_minimize_bb.cpp — CPU Barzilai–Borwein minimiser (minimize_bb, the
// float64 reference of MinimizeBBGPU; mumax3 Minimize() algorithm).
// Tag: [minimize_bb]

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <memory>

#include "micromag/demag.hpp"
#include "micromag/effective_field.hpp"
#include "micromag/exchange.hpp"
#include "micromag/field.hpp"
#include "micromag/geom_mask.hpp"
#include "micromag/grid.hpp"
#include "micromag/material.hpp"
#include "micromag/material_field.hpp"
#include "micromag/solver.hpp"
#include "micromag/zeeman.hpp"

using namespace micromag;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

void fill(VectorField3D& m, Vec3 v) {
    const Real n = v.norm();
    for (Index i = 0; i < m.size(); ++i) m[i] = v / n;
}

Vec3 avg(const VectorField3D& m) {
    Vec3 s{0, 0, 0};
    for (Index i = 0; i < m.size(); ++i) s += m[i];
    return s / static_cast<Real>(m.size());
}

}  // namespace

TEST_CASE("minimize_bb: default h_init is mumax3's 1e-4 /T in A/m units", "[minimize_bb]") {
    MinimizeBBOptions o;
    REQUIRE_THAT(o.h_init, WithinRel(constants::mu_0 * 1e-4, 1e-15));
    REQUIRE(o.samples == 10);
    REQUIRE_THAT(o.stop_max_dm, WithinRel(1e-6, 1e-15));
}

TEST_CASE("minimize_bb: single cell aligns with the Zeeman field", "[minimize_bb]") {
    StructuredGrid g(1, 1, 1, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g);
    fill(m, {1, 0, 0.2});

    const Vec3 hdir = Vec3{0.3, 1.0, -0.5} / Vec3{0.3, 1.0, -0.5}.norm();
    EffectiveFieldSum heff;
    heff.add(std::make_unique<ZeemanField>(hdir * 1e5));

    auto r = minimize_bb(m, mat, heff);
    INFO("steps=" << r.steps << " max_torque=" << r.max_torque);
    REQUIRE(r.converged);
    REQUIRE(r.steps >= 10);
    REQUIRE(m[0].dot(hdir) > 1.0 - 1e-9);
    REQUIRE(r.max_torque < 1.0);
    REQUIRE(r.window_max_dm <= 1e-6);
}

TEST_CASE("minimize_bb: uniform film relaxes to the in-plane field direction", "[minimize_bb]") {
    StructuredGrid g(8, 8, 1, 5e-9, 5e-9, 3e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g);
    fill(m, {1, 0.3, 0.1});

    EffectiveFieldSum heff;
    heff.add(std::make_unique<DemagField>(g));
    heff.add(std::make_unique<ExchangeField>());
    heff.add(std::make_unique<ZeemanField>(Vec3{0, 2e5, 0}));

    auto r = minimize_bb(m, mat, heff);
    const Vec3 a = avg(m);
    INFO("steps=" << r.steps << " <m>=(" << a.x << "," << a.y << "," << a.z << ")");
    REQUIRE(r.converged);
    REQUIRE(a.y > 0.99);
    REQUIRE(std::abs(a.z) < 1e-3);
    REQUIRE(r.max_torque < 50.0);   // stop is on dm (1e-6), not torque

    // Same minimum as the damping-only relax().
    VectorField3D mr(g);
    fill(mr, {1, 0.3, 0.1});
    RelaxOptions ro; ro.threshold = 1e-2; ro.max_steps = 2'000'000;
    relax(mr, mat, heff, ro);
    double rms = 0;
    for (Index i = 0; i < m.size(); ++i) { const Vec3 d = m[i] - mr[i]; rms += d.dot(d); }
    rms = std::sqrt(rms / static_cast<double>(m.size()));
    INFO("RMS |m_bb - m_relax| = " << rms);
    REQUIRE(rms < 1e-4);
}

TEST_CASE("minimize_bb: stop criterion honours samples and stop_max_dm", "[minimize_bb]") {
    StructuredGrid g(1, 1, 1, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();
    EffectiveFieldSum heff;
    heff.add(std::make_unique<ZeemanField>(Vec3{0, 0, 1e5}));

    SECTION("huge stop: exactly `samples` steps") {
        for (int ns : {1, 3, 10, 25}) {
            VectorField3D m(g); fill(m, {1, 0, 0.1});
            MinimizeBBOptions o; o.stop_max_dm = 10.0; o.samples = ns;
            auto r = minimize_bb(m, mat, heff, o);
            REQUIRE(r.converged);
            REQUIRE(r.steps == ns);
        }
    }
    SECTION("stop = 0 never converges; max_steps / throw") {
        VectorField3D m(g); fill(m, {1, 0, 0.1});
        MinimizeBBOptions o; o.stop_max_dm = -1.0; o.max_steps = 40;
        auto r = minimize_bb(m, mat, heff, o);
        REQUIRE_FALSE(r.converged);
        REQUIRE(r.steps == 40);
        o.throw_on_max_steps = true;
        fill(m, {1, 0, 0.1});
        REQUIRE_THROWS_AS(minimize_bb(m, mat, heff, o), std::runtime_error);
    }
    SECTION("larger samples never stops earlier") {
        VectorField3D m1(g), m2(g); fill(m1, {1, 0, 0.1}); fill(m2, {1, 0, 0.1});
        MinimizeBBOptions o1; o1.samples = 2;
        MinimizeBBOptions o2; o2.samples = 30;
        auto r1 = minimize_bb(m1, mat, heff, o1);
        auto r2 = minimize_bb(m2, mat, heff, o2);
        REQUIRE(r1.converged); REQUIRE(r2.converged);
        REQUIRE(r2.steps >= r1.steps);
        REQUIRE(r2.steps >= 30);
    }
    SECTION("wall_clock_s = 0 takes no step; invalid samples throws") {
        VectorField3D m(g); fill(m, {1, 0, 0.1});
        MinimizeBBOptions o; o.wall_clock_s = 0.0;
        auto r = minimize_bb(m, mat, heff, o);
        REQUIRE(r.steps == 0);
        REQUIRE_FALSE(r.converged);
        REQUIRE(r.max_torque > 0.0);
        o.wall_clock_s = -1.0; o.samples = 0;
        REQUIRE_THROWS_AS(minimize_bb(m, mat, heff, o), std::invalid_argument);
    }
}

TEST_CASE("minimize_bb: BB1 on even steps, BB2 on odd steps", "[minimize_bb]") {
    StructuredGrid g(6, 6, 1, 5e-9, 5e-9, 3e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g);
    for (Index i = 0; i < m.size(); ++i) {
        const double a = 0.4 * static_cast<double>(i);
        m[i] = Vec3{std::cos(a), std::sin(a), 0.3};
    }
    m.normalize();
    EffectiveFieldSum heff;
    heff.add(std::make_unique<DemagField>(g));
    heff.add(std::make_unique<ExchangeField>());
    heff.add(std::make_unique<ZeemanField>(Vec3{3e4, 1e4, 0}));

    MinimizeBBOptions o; o.record_history = true; o.max_steps = 30; o.stop_max_dm = -1;
    auto r = minimize_bb(m, mat, heff, o);
    REQUIRE(r.history.size() == 30u);
    REQUIRE_THAT(r.history[0].h_used, WithinRel(o.h_init, 1e-15));
    int n_differ = 0;
    for (std::size_t s = 0; s + 1 < r.history.size(); ++s) {
        const auto& st = r.history[s];
        const double bb1 = st.dmdm / st.dmdk;
        const double bb2 = st.dmdk / st.dkdk;
        const double expect = (s % 2 == 0) ? bb1 : bb2;
        REQUIRE_THAT(r.history[s + 1].h_used, WithinRel(expect, 1e-12));
        if (std::abs(bb1 - bb2) > 1e-3 * std::abs(bb1)) ++n_differ;
        // dk sign (mumax3): with k the descent direction, dm·dk > 0 near a minimum
    }
    REQUIRE(n_differ > 0);                       // the two formulas really differ
}

TEST_CASE("minimize_bb: dk sign gives positive BB steps on a convex problem", "[minimize_bb]") {
    // Single cell, 40 deg from the field: E(theta) is convex there, so with the
    // mumax3 sign dk = k0 - k every dm.dk > 0 and every BB step h > 0. With
    // the opposite sign h would be negative and the iteration would go uphill.
    StructuredGrid g(1, 1, 1, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g);
    const double th = 40.0 * constants::pi / 180.0;
    m[0] = Vec3{std::sin(th), 0, std::cos(th)};
    EffectiveFieldSum heff;
    heff.add(std::make_unique<ZeemanField>(Vec3{0, 0, 1e5}));
    MinimizeBBOptions o; o.record_history = true;
    auto r = minimize_bb(m, mat, heff, o);
    REQUIRE(r.converged);
    REQUIRE(r.history.size() >= 4u);
    for (std::size_t s = 0; s < 4; ++s) {
        REQUIRE(r.history[s].dmdk > 0.0);
        REQUIRE(r.history[s].h_used > 0.0);
    }
}

TEST_CASE("minimize_bb: Ms = 0 cells and m = 0 cells are excluded", "[minimize_bb]") {
    StructuredGrid g(8, 8, 1, 5e-9, 5e-9, 3e-9);
    Material mat = Material::permalloy();

    SECTION("per-cell Ms = 0") {
        MaterialField3D matf(g, mat);
        for (Index i = 0; i < 8; ++i) matf.Ms_field()[i] = 0.0;   // first row non-magnetic
        VectorField3D m(g);
        fill(m, {1, 0.2, 0});
        for (Index i = 0; i < 8; ++i) m[i] = Vec3{0, 0, 1};       // frozen garbage
        EffectiveFieldSum heff;   // Zeeman only: cells independent
        heff.add(std::make_unique<ZeemanField>(Vec3{0, 1e5, 0}));
        auto r = minimize_bb(m, mat, heff, {}, &matf);
        REQUIRE(r.converged);
        for (Index i = 0; i < 8; ++i) REQUIRE(m[i].z == 1.0);    // never moved
        for (Index i = 8; i < m.size(); ++i) REQUIRE(m[i].y > 0.999);
    }
    SECTION("geometry mask: m = 0 outside stays 0, no NaN") {
        auto mask = circle(g, 18e-9);
        VectorField3D m(g);
        fill(m, {1, 0.2, 0});
        m.apply_mask(mask);
        auto exch = std::make_unique<ExchangeField>();
        exch->set_mask(&mask);
        EffectiveFieldSum heff;
        heff.add(std::make_unique<DemagField>(g));
        heff.add(std::move(exch));
        heff.add(std::make_unique<ZeemanField>(Vec3{0, 1e5, 0}));
        auto r = minimize_bb(m, mat, heff);
        REQUIRE(r.converged);
        for (Index i = 0; i < m.size(); ++i) {
            REQUIRE(std::isfinite(m[i].x));
            if (mask[i] < 0.5) REQUIRE(m[i].norm() == 0.0);
            else               REQUIRE_THAT(m[i].norm(), WithinAbs(1.0, 1e-12));
        }
    }
}

TEST_CASE("minimize_bb: layered-z grid converges", "[minimize_bb]") {
    const double NM = 1e-9;
    StructuredGrid g(6, 6, 5 * NM, 5 * NM, {1 * NM, 3 * NM, 2 * NM});
    Material mat = Material::permalloy();
    VectorField3D m(g);
    fill(m, {1, 0.4, 0.3});
    EffectiveFieldSum heff;
    heff.add(std::make_unique<DemagField>(g));
    heff.add(std::make_unique<ExchangeField>());
    heff.add(std::make_unique<ZeemanField>(Vec3{0, 1.5e5, 0}));
    auto r = minimize_bb(m, mat, heff);
    REQUIRE(r.converged);
    REQUIRE(avg(m).y > 0.99);
    for (Index i = 0; i < m.size(); ++i)
        REQUIRE_THAT(m[i].norm(), WithinAbs(1.0, 1e-12));
}
