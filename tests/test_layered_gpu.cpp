// Non-uniform layer thickness along z — GPU tests, tags [gpu][layered].
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include "micromag/batched_demag_gpu.hpp"
#include "micromag/batched_llg_gpu.hpp"
#include "micromag/demag.hpp"
#include "micromag/demag_gpu.hpp"
#include "micromag/demag_layered.hpp"
#include "micromag/demag_layered_gpu.hpp"
#include "micromag/demag_periodic_gpu.hpp"
#include "micromag/depondt_integrator_gpu.hpp"
#include "micromag/dmi_gpu.hpp"
#include "micromag/effective_field.hpp"
#include "micromag/exchange.hpp"
#include "micromag/exchange_gpu.hpp"
#include "micromag/field.hpp"
#include "micromag/field_kernels_gpu.hpp"
#include "micromag/grid.hpp"
#include "micromag/heun_integrator_gpu.hpp"
#include "micromag/integrator.hpp"
#include "micromag/material.hpp"
#include "micromag/relax_gpu.hpp"
#include "micromag/rk45_integrator_gpu.hpp"
#include "micromag/rk4_integrator_gpu.hpp"
#include "micromag/spin_torque_gpu.hpp"
#include "micromag/surface_anisotropy_gpu.hpp"
#include "micromag/zeeman.hpp"

using namespace micromag;

namespace {

#ifdef MICROMAG_FLOAT32
constexpr double kTolDemag = 2e-5;   // single-precision GPU kernels
#else
constexpr double kTolDemag = 1e-11;
#endif

void fill_random(VectorField3D& m, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<Real> n(0.0, 1.0);
    for (Index i = 0; i < m.size(); ++i) m[i] = {n(rng), n(rng), n(rng)};
    m.normalize();
}

VectorField3D field_of(const IEffectiveField& f, const VectorField3D& m, const Material& mat) {
    VectorField3D H(m.grid());
    H.set_uniform({0, 0, 0});
    f.accumulate(m, mat, H);
    return H;
}

double max_diff_rel(const VectorField3D& a, const VectorField3D& b) {
    double d = 0, mx = 0;
    for (Index i = 0; i < a.size(); ++i) {
        d = std::max(d, (a[i] - b[i]).norm());
        mx = std::max(mx, b[i].norm());
    }
    return d / mx;
}

}  // namespace

TEST_CASE("GPU layered demag: matches CPU layered demag", "[gpu][layered]") {
    StructuredGrid g(13, 10, 2e-9, 2.5e-9, {0.6e-9, 2.4e-9, 1.2e-9, 0.6e-9});
    Material mat; mat.Ms = 8e5;
    VectorField3D m(g);
    fill_random(m, 41);
    DemagField cpu(g);
    DemagFieldGPU gpu(g);
    REQUIRE(cpu.is_layered());
    REQUIRE(gpu.is_layered());
    const VectorField3D Hc = field_of(cpu, m, mat), Hg = field_of(gpu, m, mat);
    const double e = max_diff_rel(Hg, Hc);
    const double eE = std::abs(gpu.energy(m, mat) / cpu.energy(m, mat) - 1);
    std::printf("[layered][gpu] GPU vs CPU layered demag: field %.2e energy %.2e\n", e, eE);
    CHECK(e < kTolDemag);
    CHECK(eE < kTolDemag);
}

TEST_CASE("GPU layered demag T1/T2: equal thickness and fine-grid average", "[gpu][layered]") {
    Material mat; mat.Ms = 1e6;
    // T1: layered engine on a uniform grid == uniform DemagFieldGPU
    StructuredGrid gu(12, 9, 4, 2.5e-9, 3e-9, 1.7e-9);
    VectorField3D mu(gu);
    fill_random(mu, 5);
    // Both engines take the far-field switch from demag_far_field_rho() → the
    // default layered kernel and the default uniform kernel are the same tensor.
    DemagFieldGPU uni(gu);
    LayeredDemagFieldGPU lay(gu);
    const double e1 = max_diff_rel(field_of(lay, mu, mat), field_of(uni, mu, mat));
    // T2: unequal layers (1,3,2,1) x 0.8 nm vs fine uniform GPU grid, sub-layer average
    const int sub[4] = {1, 3, 2, 1};
    const double h = 0.8e-9;
    StructuredGrid gl(10, 8, 2e-9, 2e-9, {h, 3 * h, 2 * h, h});
    StructuredGrid gf(10, 8, 7, 2e-9, 2e-9, h);
    VectorField3D ml(gl), mf(gf);
    fill_random(ml, 6);
    Index kf = 0;
    for (Index k = 0; k < 4; ++k)
        for (int r = 0; r < sub[k]; ++r, ++kf)
            for (Index j = 0; j < 8; ++j) for (Index i = 0; i < 10; ++i)
                mf.at(i, j, kf) = ml.at(i, j, k);
    DemagFieldGPU dl(gl), df(gf);
    const VectorField3D Hl = field_of(dl, ml, mat), Hf = field_of(df, mf, mat);
    VectorField3D Havg(gl);
    Havg.set_uniform({0, 0, 0});
    kf = 0;
    for (Index k = 0; k < 4; ++k)
        for (int r = 0; r < sub[k]; ++r, ++kf)
            for (Index j = 0; j < 8; ++j) for (Index i = 0; i < 10; ++i)
                Havg.at(i, j, k) += Hf.at(i, j, kf) / static_cast<Real>(sub[k]);
    const double e2 = max_diff_rel(Hl, Havg);
    std::printf("[layered][gpu] T1 equal thickness %.2e; T2 fine-grid average %.2e\n", e1, e2);
    CHECK(e1 < kTolDemag);
    CHECK(e2 < kTolDemag);
}

TEST_CASE("GPU layered exchange: matches CPU flux form", "[gpu][layered]") {
    StructuredGrid g(9, 6, 2e-9, 3e-9, {0.5e-9, 1.5e-9, 1e-9, 3e-9, 2e-9});
    Material mat; mat.Ms = 8e5; mat.A_exchange = 1.3e-11;
    VectorField3D m(g);
    fill_random(m, 8);
    for (auto bc : {BoundaryCondition::Neumann, BoundaryCondition::Periodic}) {
        ExchangeField cpu(bc);
        ExchangeFieldGPU gpu(g, bc);
        REQUIRE(gpu.is_layered());
        REQUIRE(gpu.has_geometry());   // forces the per-field (non-fused) path
        const double e = max_diff_rel(field_of(gpu, m, mat), field_of(cpu, m, mat));
        std::printf("[layered][gpu] exchange GPU vs CPU (%s): %.2e\n",
                    bc == BoundaryCondition::Neumann ? "Neumann" : "periodic", e);
#ifdef MICROMAG_FLOAT32
        CHECK(e < 1e-5);
#else
        CHECK(e < 1e-12);
#endif
        CHECK(std::abs(gpu.energy(m, mat) / cpu.energy(m, mat) - 1) < 1e-12);
    }
}

TEST_CASE("GPU layered dynamics: RK4 GPU == CPU RK4 on a 3+1 nm stack", "[gpu][layered]") {
    StructuredGrid g(16, 8, 4e-9, 4e-9, {3e-9, 1e-9});
    Material mat = Material::permalloy();
    mat.alpha = 0.02;
    const Vec3 Hext{-24.6e-3 / constants::mu_0, 4.3e-3 / constants::mu_0, 0};
    VectorField3D m0(g);
    for (Index i = 0; i < g.size(); ++i) {
        const Vec3 v = (i < 128) ? Vec3{1, 0.3, 0.2} : Vec3{1, 0.7, -0.1};
        m0[i] = v / v.norm();
    }
    const double dt = 2e-14;
    const int steps = 2000;   // 40 ps
    // CPU
    VectorField3D mc = m0;
    auto demag = std::make_shared<DemagField>(g);
    auto exch = std::make_shared<ExchangeField>();
    auto zee = std::make_shared<ZeemanField>(Hext);
    EffectiveFieldSum heff;
    heff.add(demag); heff.add(exch); heff.add(zee);
    RK4Integrator rk(dt);
    for (int s = 0; s < steps; ++s) rk.step(mc, mat, heff);
    // GPU (fixed-field overload → exercises has_geometry() fallback + demag gpu_ptr)
    DemagFieldGPU dg(g);
    ExchangeFieldGPU eg(g);
    ZeemanFieldGPU zg(g, Hext);
    RK4IntegratorGPU rg(g, dt);
    rg.upload(m0);
    for (int s = 0; s < steps; ++s) rg.step(mat, dg, eg, zg);
    VectorField3D mg(g);
    rg.download(mg);
    double d = 0;
    for (Index i = 0; i < g.size(); ++i) d = std::max(d, (mg[i] - mc[i]).norm());
    const Vec3 a = mean_magnetization(mc), b = mean_magnetization(mg);
    std::printf("[layered][gpu] RK4 40 ps GPU vs CPU: max|dm| %.2e, <m>_cpu (%.6f %.6f %.6f) "
                "<m>_gpu (%.6f %.6f %.6f)\n", d, a.x, a.y, a.z, b.x, b.y, b.z);
#ifdef MICROMAG_FLOAT32
    CHECK(d < 1e-3);
#else
    CHECK(d < 1e-9);
#endif
}

TEST_CASE("GPU layered dynamics: RK45 GPU (FieldSumGPU) tracks CPU RK45", "[gpu][layered]") {
    StructuredGrid g(16, 8, 4e-9, 4e-9, {3e-9, 1e-9});
    Material mat = Material::permalloy();
    mat.alpha = 0.02;
    const Vec3 Hext{-24.6e-3 / constants::mu_0, 4.3e-3 / constants::mu_0, 0};
    VectorField3D m0(g);
    m0.set_uniform(Vec3{1, 0.3, 0.2} / Vec3{1, 0.3, 0.2}.norm());
    const double T = 0.1e-9;
    VectorField3D mc = m0;
    auto demag = std::make_shared<DemagField>(g);
    auto exch = std::make_shared<ExchangeField>();
    auto zee = std::make_shared<ZeemanField>(Hext);
    EffectiveFieldSum heff;
    heff.add(demag); heff.add(exch); heff.add(zee);
    RK45Integrator::Options oc; oc.rtol = 1e-9; oc.atol = 1e-11;
    RK45Integrator rc(oc);
    double t = 0;
    while (t < T) t += rc.step(mc, mat, heff);
    const double tc = t;
    DemagFieldGPU dg(g);
    ExchangeFieldGPU eg(g);
    ZeemanFieldGPU zg(g, Hext);
    FieldSumGPU fs;
    fs.add(eg); fs.add(zg);
    RK45IntegratorGPU::Options og; og.rtol = 1e-9; og.atol = 1e-11;
    RK45IntegratorGPU rgpu(g, og);
    rgpu.upload(m0);
    t = 0;
    while (t < T) t += rgpu.step(mat, dg, fs);
    VectorField3D mg(g);
    rgpu.download(mg);
    const Vec3 a = mean_magnetization(mc), b = mean_magnetization(mg);
    std::printf("[layered][gpu] RK45 ~0.1 ns: CPU t=%.4e <m>(%.6f %.6f %.6f) | GPU t=%.4e "
                "<m>(%.6f %.6f %.6f)\n", tc, a.x, a.y, a.z, t, b.x, b.y, b.z);
    // End times differ by < one step; compare loosely.
    CHECK((a - b).norm() < 5e-3);
}

TEST_CASE("GPU layered thermal: Heun and Depondt sigma per layer ∝ 1/sqrt(t_k)",
          "[gpu][layered][thermal]") {
    StructuredGrid g(64, 64, 2e-9, 2e-9, {1e-9, 3e-9});
    Material mat; mat.Ms = 8e5; mat.alpha = 0.1; mat.A_exchange = 0;
    const double T = 300, dt = 1e-14;
    VectorField3D m0(g); m0.set_uniform({0, 0, 1});
    ZeroDemagGPU nodemag;
    auto layer_std = [&](const VectorField3D& m, int k) {
        double s2 = 0; long n = 0;
        for (Index i = k * 4096; i < (k + 1) * 4096; ++i) { s2 += m[i].x * m[i].x + m[i].y * m[i].y; n += 2; }
        return std::sqrt(s2 / n);
    };
    // Heun (fixed-field overload, zero exchange/Zeeman)
    {
        ExchangeFieldGPU eg(g);
        ZeemanFieldGPU zg(g);
        HeunIntegratorGPU h(g, dt, 7);
        h.upload(m0);
        h.step(mat, nodemag, eg, zg, T);
        VectorField3D m(g); h.download(m);
        const double r = layer_std(m, 0) / layer_std(m, 1);
        std::printf("[layered][gpu] Heun one-step transverse std ratio layer0/layer1 %.4f "
                    "(sqrt3 = %.4f)\n", r, std::sqrt(3.0));
        CHECK(std::abs(r / std::sqrt(3.0) - 1) < 0.03);
    }
    // Depondt–Mertens (FieldSumGPU overload)
    {
        ExchangeFieldGPU eg(g);
        FieldSumGPU fs; fs.add(eg);
        DepondtMertensGPU d(g, dt, 7);
        d.upload(m0);
        d.step(mat, nodemag, fs, T);
        VectorField3D m(g); d.download(m);
        const double r = layer_std(m, 0) / layer_std(m, 1);
        std::printf("[layered][gpu] Depondt one-step transverse std ratio layer0/layer1 %.4f\n", r);
        CHECK(std::abs(r / std::sqrt(3.0) - 1) < 0.03);
    }
}

TEST_CASE("GPU layered MinimizeGPU: runs on a layered grid (smoke)", "[gpu][layered]") {
    // Layered (1 nm + 3 nm) vs the equivalent uniform 1 nm grid, same options.
    Material mat = Material::permalloy();
    auto run = [&](const StructuredGrid& g, int& steps) {
        VectorField3D m(g);
        m.set_uniform(Vec3{1, 1, 0.3} / Vec3{1, 1, 0.3}.norm());
        DemagFieldGPU dg(g);
        ExchangeFieldGPU eg(g);
        ZeemanFieldGPU zg(g, {2e5, 0, 0});
        MinimizeGPU mn(g);
        mn.upload(m);
        MinimizeGPU::Options o;
        o.threshold = 10.0;     // converge both grids so the end states are comparable
        o.max_steps = 200000;
        steps = mn.run(mat, dg, eg, zg, nullptr, o);
        mn.download(m);
        return mean_magnetization(m);
    };
    int sl = 0, su = 0;
    const Vec3 ml = run(StructuredGrid(8, 8, 4e-9, 4e-9, {1e-9, 3e-9}), sl);
    const Vec3 mu = run(StructuredGrid(8, 8, 4, 4e-9, 4e-9, 1e-9), su);
    std::printf("[layered][gpu] MinimizeGPU layered: %d steps <m>=(%.5f %.5f %.5f); "
                "uniform 1nm: %d steps <m>=(%.5f %.5f %.5f)\n",
                sl, ml.x, ml.y, ml.z, su, mu.x, mu.y, mu.z);
    // Runs on a layered grid (volume-weighted line-search energy), converges,
    // and reaches the same state as the equivalent uniform grid.
    CHECK(std::isfinite(ml.x));
    // float32 builds: the energy-acceptance line search cannot resolve energy
    // changes below the float32 round-off of the total energy, so MinimizeGPU
    // stalls at a residual torque of tens to hundreds of A/m (known limitation;
    // use RelaxGPU or the float64 build for tight convergence). The end state
    // is still checked below.
#ifndef MICROMAG_FLOAT32
    CHECK(sl < 200000);
    CHECK(su < 200000);
#endif
    CHECK(ml.x > 0.99);
    CHECK((ml - mu).norm() < 1e-2);
}

TEST_CASE("GPU layered: unsupported GPU features reject non-uniform z", "[gpu][layered][guard]") {
    StructuredGrid g(8, 8, 2e-9, 2e-9, {1e-9, 2e-9});
    REQUIRE_THROWS_AS(DemagFieldPeriodicGPU(g), std::invalid_argument);
    // BatchedDemagGPU / BatchedLLGGPU accept layered grids since 2026-12
    // (tests/test_layered_batched_gpu.cpp).
    REQUIRE_THROWS_AS(BulkDMIFieldGPU(g, 1e-3), std::invalid_argument);
    REQUIRE_THROWS_AS(SurfaceAnisotropyFieldGPU(1e-3, g), std::invalid_argument);
    REQUIRE_THROWS_AS(ZhangLiSTTGPU(g, {1e11, 0, 0}, 0.5, 0.05), std::invalid_argument);
    REQUIRE_NOTHROW(InterfacialDMIFieldGPU(g, 1e-3));
}
