// Dynamics check for non-uniform layer thickness (tag [layered][dynamics]).
//
// A 4 nm permalloy film discretised in z as a 3 nm + 1 nm layered stack is
// integrated with RK45 for 0.2 ns and compared with uniform-z fine grids
// (dz = 1, 0.5 nm; reference dz = 0.25 nm) and with a refined layered stack
// (1.5, 1.5, 0.5, 0.5 nm). The volume-weighted mean magnetisation <m>(t) is
// sampled every 10 ps. Reports max_t |<m> - <m>_ref| for each discretisation.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "micromag/demag.hpp"
#include "micromag/effective_field.hpp"
#include "micromag/exchange.hpp"
#include "micromag/field.hpp"
#include "micromag/grid.hpp"
#include "micromag/integrator.hpp"
#include "micromag/material.hpp"
#include "micromag/zeeman.hpp"

using namespace micromag;

namespace {

// Initial state: tilted and varying linearly through the thickness, so the
// z-exchange and the z-dependence of the demag field both act from t = 0.
Vec3 m0_of(double zrel) {
    const Vec3 v{1.0, 0.3 + 0.4 * zrel, 0.2 - 0.3 * zrel};
    return v / v.norm();
}

std::vector<Vec3> run_stack(const StructuredGrid& g, double t_end, int n_samples) {
    Material mat = Material::permalloy();
    mat.alpha = 0.02;
    auto demag = std::make_shared<DemagField>(g);
    auto exch  = std::make_shared<ExchangeField>();
    auto zee   = std::make_shared<ZeemanField>(Vec3{-24.6e-3 / constants::mu_0,
                                                    4.3e-3 / constants::mu_0, 0});
    EffectiveFieldSum heff;
    heff.add(demag); heff.add(exch); heff.add(zee);

    VectorField3D m(g);
    for (Index k = 0; k < g.nz(); ++k) {
        const Vec3 v = m0_of(g.cell_center(0, 0, k).z / g.extent().z);
        for (Index j = 0; j < g.ny(); ++j)
            for (Index i = 0; i < g.nx(); ++i) m.at(i, j, k) = v;
    }
    RK45Integrator::Options o;
    o.rtol = 1e-8; o.atol = 1e-10; o.dt_max = 1e-13; o.dt_init = 1e-14;
    std::vector<Vec3> out;
    out.push_back(mean_magnetization(m));
    double t = 0, dt_next = o.dt_init;
    for (int s = 1; s <= n_samples; ++s) {
        const double ts = t_end * s / n_samples;
        // Fresh integrator per segment (FSAL cache must not outlive the
        // landing step that modifies m from outside).
        o.dt_init = dt_next;
        RK45Integrator rk(o);
        while (t + rk.dt_current() < ts) t += rk.step(m, mat, heff);
        dt_next = rk.dt_current();
        // Land exactly on the sample time with one RK4 step (h < accepted dt).
        if (ts - t > 0) {
            RK4Integrator rk4(ts - t);
            rk4.step(m, mat, heff);
            t = ts;
        }
        out.push_back(mean_magnetization(m));
    }
    return out;
}

double max_dev(const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
    double d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, (a[i] - b[i]).norm());
    return d;
}

void run_case(Index nx, Index ny, double dx, bool with_quarter) {
    const double T = 0.2e-9;
    const int NS = 20;
    StructuredGrid gL1(nx, ny, dx, dx, {3e-9, 1e-9});
    StructuredGrid gL2(nx, ny, dx, dx, {1.5e-9, 1.5e-9, 0.5e-9, 0.5e-9});
    StructuredGrid gU1(nx, ny, 4, dx, dx, 1e-9);
    StructuredGrid gU05(nx, ny, 8, dx, dx, 0.5e-9);
    const auto L1 = run_stack(gL1, T, NS);
    const auto L2 = run_stack(gL2, T, NS);
    const auto U1 = run_stack(gU1, T, NS);
    const auto U05 = run_stack(gU05, T, NS);
    const std::vector<Vec3>* ref = &U05;
    std::vector<Vec3> U025;
    if (with_quarter) {
        StructuredGrid gU025(nx, ny, 16, dx, dx, 0.25e-9);
        U025 = run_stack(gU025, T, NS);
        ref = &U025;
    }
    std::printf("[layered] dynamics %lldx%lld x %.0fnm, 4 nm Py, RK45 0.2 ns, ref = uniform dz=%s nm\n",
                (long long)nx, (long long)ny, dx * 1e9, with_quarter ? "0.25" : "0.5");
    std::printf("[layered]   max_t|<m>-<m>_ref|: layered(3,1) %.3e  layered(1.5,1.5,.5,.5) %.3e  "
                "uniform dz=1 %.3e%s",
                max_dev(L1, *ref), max_dev(L2, *ref), max_dev(U1, *ref),
                with_quarter ? "" : "\n");
    if (with_quarter) std::printf("  uniform dz=0.5 %.3e\n", max_dev(U05, *ref));
    std::printf("[layered]   <m>(0.2ns): L(3,1) (%.6f, %.6f, %.6f)  ref (%.6f, %.6f, %.6f)\n",
                L1.back().x, L1.back().y, L1.back().z, ref->back().x, ref->back().y, ref->back().z);
    std::printf("[layered]   max_t|L(3,1)-U(dz=1)| %.3e\n", max_dev(L1, U1));
    // Refining the layered stack must reduce the deviation from the reference.
    CHECK(max_dev(L2, *ref) < max_dev(L1, *ref));
    if (with_quarter) CHECK(max_dev(U05, *ref) < max_dev(U1, *ref));
    // The 3 nm + 1 nm stack stays close to the fine solution (strong exchange).
    CHECK(max_dev(L1, *ref) < 2e-2);
}

}  // namespace

TEST_CASE("Layered dynamics: 3+1 nm stack vs fine uniform grids (small)",
          "[layered][dynamics]") {
    run_case(8, 4, 5e-9, false);
}

TEST_CASE("Layered dynamics: 3+1 nm stack vs fine uniform grids (32x16, ref dz=0.25 nm)",
          "[layered][dynamics][.slow]") {
    run_case(32, 16, 4e-9, true);
}
