// test_minimize_bb_gpu.cpp — MinimizeBBGPU (Barzilai–Borwein, mumax3
// Minimize()) vs the CPU float64 reference minimize_bb().
// Tag: [minimize_bb][gpu]

#ifdef MICROMAG_CUDA

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <memory>

#include "gpu_test_tol.hpp"
#include "micromag/demag.hpp"
#include "micromag/demag_gpu.hpp"
#include "micromag/effective_field.hpp"
#include "micromag/effective_field_gpu_iface.hpp"
#include "micromag/exchange.hpp"
#include "micromag/exchange_gpu.hpp"
#include "micromag/field.hpp"
#include "micromag/field_kernels_gpu.hpp"
#include "micromag/geom_mask.hpp"
#include "micromag/grid.hpp"
#include "micromag/material.hpp"
#include "micromag/relax_gpu.hpp"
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

double max_diff(const VectorField3D& a, const VectorField3D& b) {
    double d = 0;
    for (Index i = 0; i < a.size(); ++i) d = std::max(d, (a[i] - b[i]).norm());
    return d;
}

// Textured start for the CPU/GPU comparison (exercises demag + exchange).
void textured(VectorField3D& m) {
    for (Index i = 0; i < m.size(); ++i) {
        const double a = 0.15 * static_cast<double>(i);
        m[i] = Vec3{std::cos(a), 0.5 + 0.3 * std::sin(a), 0.2};
    }
    m.normalize();
}

}  // namespace

TEST_CASE("MinimizeBBGPU: single cell aligns with the Zeeman field", "[minimize_bb][gpu]") {
    StructuredGrid g(1, 1, 1, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g);
    fill(m, {1, 0, 0.2});
    const Vec3 hdir = Vec3{0.3, 1.0, -0.5} / Vec3{0.3, 1.0, -0.5}.norm();

    ZeroDemagGPU nodemag;
    FieldSumGPU fs;
    ZeemanFieldGPU zee(g, hdir * 1e5);
    fs.add(zee);

    MinimizeBBGPU bb(g);
    bb.upload(m);
    const int steps = bb.run(mat, nodemag, fs);
    bb.download(m);
    INFO("steps=" << steps << " torque=" << bb.max_torque());
    REQUIRE(bb.converged());
    REQUIRE(steps == bb.steps());
    REQUIRE(steps >= 10);
    REQUIRE(m[0].dot(hdir) > 1.0 - gtol(1e-9, 1e-6));
    REQUIRE(bb.window_max_dm() <= 1e-6);
}

TEST_CASE("MinimizeBBGPU: uniform film converges (float64 and float32)", "[minimize_bb][gpu]") {
    StructuredGrid g(16, 16, 1, 5e-9, 5e-9, 3e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g);
    fill(m, {1, 0.3, 0.1});

    DemagFieldGPU demag(g);
    ExchangeFieldGPU exch(g);
    ZeemanFieldGPU zee(g, Vec3{0, 2e5, 0});

    MinimizeBBGPU bb(g);
    bb.upload(m);
    const int steps = bb.run(mat, demag, exch, zee);
    bb.download(m);
    const Vec3 a = avg(m);
    INFO("steps=" << steps << " <my>=" << a.y << " torque=" << bb.max_torque()
         << " window dm=" << bb.window_max_dm());
    REQUIRE(bb.converged());             // also in float32: the stop is on dm
    REQUIRE(a.y > 0.99);
    REQUIRE(std::abs(a.z) < 1e-3);
    for (Index i = 0; i < m.size(); ++i)
        REQUIRE_THAT(m[i].norm(), WithinAbs(1.0, gtol(1e-12, 1e-6)));

    // Same state as the damping-only RelaxGPU.
    VectorField3D mr(g);
    fill(mr, {1, 0.3, 0.1});
    RelaxGPU relax(g);
    relax.upload(mr);
    RelaxGPU::Options ro; ro.threshold = gtol(1e-2, 5.0); ro.max_steps = 2'000'000;
    relax.run(mat, demag, exch, zee, nullptr, ro);
    relax.download(mr);
    double rms = 0;
    for (Index i = 0; i < m.size(); ++i) { const Vec3 d = m[i] - mr[i]; rms += d.dot(d); }
    rms = std::sqrt(rms / static_cast<double>(m.size()));
    INFO("RMS |m_bb - m_relax| = " << rms);
    REQUIRE(rms < gtol(1e-4, 1e-3));
}

TEST_CASE("MinimizeBBGPU: agrees with CPU minimize_bb", "[minimize_bb][gpu]") {
    StructuredGrid g(10, 8, 2, 4e-9, 4e-9, 3e-9);
    Material mat = Material::permalloy();

    VectorField3D mc(g), mg(g);
    textured(mc);
    textured(mg);

    EffectiveFieldSum heff;
    heff.add(std::make_unique<DemagField>(g));
    heff.add(std::make_unique<ExchangeField>());
    heff.add(std::make_unique<ZeemanField>(Vec3{4e4, 2e4, 0}));

    DemagFieldGPU demag(g);
    ExchangeFieldGPU exch(g);
    ZeemanFieldGPU zee(g, Vec3{4e4, 2e4, 0});

    SECTION("first 25 steps: same h sequence and same m") {
        MinimizeBBOptions oc; oc.record_history = true; oc.max_steps = 25; oc.stop_max_dm = -1;
        auto rc = minimize_bb(mc, mat, heff, oc);
        MinimizeBBGPU bb(g);
        MinimizeBBGPU::Options og; og.record_history = true; og.max_steps = 25; og.stop_max_dm = -1;
        bb.upload(mg);
        bb.run(mat, demag, exch, zee, nullptr, og);
        bb.download(mg);
        REQUIRE(bb.history().size() == rc.history.size());
        for (std::size_t s = 0; s < rc.history.size(); ++s) {
            INFO("step " << s);
            REQUIRE_THAT(bb.history()[s].h_used, WithinRel(rc.history[s].h_used, gtol(1e-8, 5e-2)));
            REQUIRE_THAT(bb.history()[s].max_dm, WithinRel(rc.history[s].max_dm, gtol(1e-6, 5e-2)));
        }
        INFO("max |m_gpu - m_cpu| = " << max_diff(mc, mg));
        // float32: the non-monotone BB iteration amplifies single-precision
        // field round-off over 25 steps (~1e-4 with VkFFT f32).
        REQUIRE(max_diff(mc, mg) < gtol(1e-10, 1e-3));
    }
    SECTION("converged state") {
        // BB is non-monotone: round-off differences grow over ~100 steps and the
        // two runs stop at different steps. With the default stop (1e-6) the
        // final states therefore agree only to the stopping tolerance (~1e-5);
        // with a tight stop both reach the same minimum to round-off.
        MinimizeBBOptions oc; oc.stop_max_dm = gtol(1e-11, 1e-6);
        auto rc = minimize_bb(mc, mat, heff, oc);
        MinimizeBBGPU bb(g);
        MinimizeBBGPU::Options og; og.stop_max_dm = gtol(1e-11, 1e-6);
        bb.upload(mg);
        bb.run(mat, demag, exch, zee, nullptr, og);
        bb.download(mg);
        INFO("cpu steps " << rc.steps << ", gpu steps " << bb.steps()
             << ", max diff " << max_diff(mc, mg));
        REQUIRE(rc.converged);
        REQUIRE(bb.converged());
        REQUIRE(max_diff(mc, mg) < gtol(1e-8, 1e-3));
        REQUIRE_THAT(bb.max_torque(), WithinAbs(rc.max_torque, gtol(1e-3, 50.0)));
    }
}

TEST_CASE("MinimizeBBGPU: samples / stop / max_steps / wall clock", "[minimize_bb][gpu]") {
    StructuredGrid g(1, 1, 1, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();
    ZeroDemagGPU nodemag;
    FieldSumGPU fs;
    ZeemanFieldGPU zee(g, Vec3{0, 0, 1e5});
    fs.add(zee);
    VectorField3D m(g);
    MinimizeBBGPU bb(g);

    for (int ns : {1, 4, 10}) {
        fill(m, {1, 0, 0.1});
        bb.upload(m);
        MinimizeBBGPU::Options o; o.stop_max_dm = 10.0; o.samples = ns;
        REQUIRE(bb.run(mat, nodemag, fs, o) == ns);
        REQUIRE(bb.converged());
    }
    fill(m, {1, 0, 0.1});
    bb.upload(m);
    MinimizeBBGPU::Options o; o.stop_max_dm = -1.0; o.max_steps = 33;
    REQUIRE(bb.run(mat, nodemag, fs, o) == 33);
    REQUIRE_FALSE(bb.converged());
    o.throw_on_max = true;
    REQUIRE_THROWS_AS(bb.run(mat, nodemag, fs, o), std::runtime_error);

    MinimizeBBGPU::Options w; w.wall_clock_s = 0.0;
    REQUIRE(bb.run(mat, nodemag, fs, w) == 0);
    REQUIRE_FALSE(bb.converged());
    w.wall_clock_s = -1.0; w.samples = 0;
    REQUIRE_THROWS_AS(bb.run(mat, nodemag, fs, w), std::invalid_argument);
}

TEST_CASE("MinimizeBBGPU: BB1 on even steps, BB2 on odd steps", "[minimize_bb][gpu]") {
    StructuredGrid g(6, 6, 1, 5e-9, 5e-9, 3e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g);
    textured(m);
    DemagFieldGPU demag(g);
    ExchangeFieldGPU exch(g);
    ZeemanFieldGPU zee(g, Vec3{3e4, 1e4, 0});
    MinimizeBBGPU bb(g);
    bb.upload(m);
    MinimizeBBGPU::Options o; o.record_history = true; o.max_steps = 30; o.stop_max_dm = -1;
    bb.run(mat, demag, exch, zee, nullptr, o);
    const auto& hs = bb.history();
    REQUIRE(hs.size() == 30u);
    REQUIRE_THAT(hs[0].h_used, WithinRel(o.h_init, 1e-12));
    for (std::size_t s = 0; s + 1 < hs.size(); ++s) {
        const double expect = (s % 2 == 0) ? hs[s].dmdm / hs[s].dmdk
                                           : hs[s].dmdk / hs[s].dkdk;
        REQUIRE_THAT(hs[s + 1].h_used, WithinRel(expect, 1e-12));
    }
}

TEST_CASE("MinimizeBBGPU: Ms = 0 cells, geometry mask, layered grid", "[minimize_bb][gpu]") {
    Material mat = Material::permalloy();

    SECTION("set_Ms_field: Ms = 0 cells never move") {
        StructuredGrid g(8, 8, 1, 5e-9, 5e-9, 3e-9);
        ScalarField3D Ms(g);
        Ms.set_uniform(mat.Ms);
        for (Index i = 0; i < 8; ++i) Ms[i] = 0.0;
        VectorField3D m(g);
        fill(m, {1, 0.2, 0});
        for (Index i = 0; i < 8; ++i) m[i] = Vec3{0, 0, 1};
        ZeroDemagGPU nodemag;
        FieldSumGPU fs;
        ZeemanFieldGPU zee(g, Vec3{0, 1e5, 0});
        fs.add(zee);
        MinimizeBBGPU bb(g);
        bb.set_Ms_field(Ms);
        REQUIRE(bb.has_active_mask());
        bb.upload(m);
        bb.run(mat, nodemag, fs);
        bb.download(m);
        REQUIRE(bb.converged());
        for (Index i = 0; i < 8; ++i) REQUIRE(m[i].z == 1.0);
        for (Index i = 8; i < m.size(); ++i) REQUIRE(m[i].y > 0.999);
        bb.clear_Ms_field();
        REQUIRE_FALSE(bb.has_active_mask());
    }
    SECTION("geometry mask: m = 0 outside stays 0, no NaN; set_mask agrees") {
        StructuredGrid g(12, 12, 1, 5e-9, 5e-9, 3e-9);
        auto mask = circle(g, 25e-9);
        DemagFieldGPU demag(g);
        ExchangeFieldGPU exch(g);
        exch.set_mask(mask);
        ZeemanFieldGPU zee(g, Vec3{0, 1e5, 0});
        VectorField3D m1(g), m2(g);
        fill(m1, {1, 0.2, 0}); m1.apply_mask(mask);
        fill(m2, {1, 0.2, 0}); m2.apply_mask(mask);

        MinimizeBBGPU bb(g);
        bb.upload(m1);
        bb.run(mat, demag, exch, zee);
        bb.download(m1);
        REQUIRE(bb.converged());
        for (Index i = 0; i < m1.size(); ++i) {
            REQUIRE(std::isfinite(m1[i].x));
            if (mask[i] < 0.5) REQUIRE(m1[i].norm() == 0.0);
            else               REQUIRE_THAT(m1[i].norm(), WithinAbs(1.0, gtol(1e-12, 1e-6)));
        }
        MinimizeBBGPU bb2(g);
        bb2.set_mask(mask);
        bb2.upload(m2);
        bb2.run(mat, demag, exch, zee);
        bb2.download(m2);
        REQUIRE(bb2.converged());
        REQUIRE(max_diff(m1, m2) < gtol(1e-12, 1e-5));
    }
    SECTION("layered-z grid: GPU converges and matches CPU") {
        const double NM = 1e-9;
        StructuredGrid g(6, 6, 5 * NM, 5 * NM, {1 * NM, 3 * NM, 2 * NM});
        VectorField3D mc(g), mg(g);
        fill(mc, {1, 0.4, 0.3});
        fill(mg, {1, 0.4, 0.3});
        EffectiveFieldSum heff;
        heff.add(std::make_unique<DemagField>(g));
        heff.add(std::make_unique<ExchangeField>());
        heff.add(std::make_unique<ZeemanField>(Vec3{0, 1.5e5, 0}));
        MinimizeBBOptions oc; oc.stop_max_dm = gtol(1e-11, 1e-6);
        auto rc = minimize_bb(mc, mat, heff, oc);
        DemagFieldGPU demag(g);
        ExchangeFieldGPU exch(g);
        ZeemanFieldGPU zee(g, Vec3{0, 1.5e5, 0});
        MinimizeBBGPU bb(g);
        bb.upload(mg);
        MinimizeBBGPU::Options og; og.stop_max_dm = gtol(1e-11, 1e-6);
        bb.run(mat, demag, exch, zee, nullptr, og);
        bb.download(mg);
        REQUIRE(rc.converged);
        REQUIRE(bb.converged());
        REQUIRE(avg(mg).y > 0.99);
        INFO("max diff " << max_diff(mc, mg));
        REQUIRE(max_diff(mc, mg) < gtol(1e-7, 1e-3));
    }
}

#endif  // MICROMAG_CUDA
