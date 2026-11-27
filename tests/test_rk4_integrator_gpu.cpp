// test_rk4_integrator_gpu.cpp — G6: RK4IntegratorGPU accuracy tests
// Runs a full LLG step (or N steps) with RK4IntegratorGPU and compares
// against the CPU RK4Integrator.
// Tag: [integ][gpu]

#ifdef MICROMAG_CUDA

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>

#include "micromag/demag.hpp"
#include "micromag/demag_gpu.hpp"
#include "micromag/effective_field.hpp"
#include "micromag/exchange.hpp"
#include "micromag/exchange_gpu.hpp"
#include "micromag/field.hpp"
#include "micromag/field_kernels_gpu.hpp"
#include "micromag/grid.hpp"
#include "micromag/integrator.hpp"
#include "micromag/material.hpp"
#include "micromag/material_field.hpp"
#include "micromag/rk4_integrator_gpu.hpp"
#include "micromag/zeeman.hpp"
#include "gpu_test_tol.hpp"

using namespace micromag;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

static double max_abs_diff(const VectorField3D& a, const VectorField3D& b) {
    double mx = 0.0;
    for (Index i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::abs(a[i].x - b[i].x));
        mx = std::max(mx, std::abs(a[i].y - b[i].y));
        mx = std::max(mx, std::abs(a[i].z - b[i].z));
    }
    return mx;
}

// ---------------------------------------------------------------------------
// T1: constructor smoke test
// ---------------------------------------------------------------------------
TEST_CASE("RK4IntegratorGPU: constructor", "[integ][gpu]") {
    StructuredGrid g(4, 4, 4, 5e-9, 5e-9, 5e-9);
    RK4IntegratorGPU integ(g, 1e-13);
    REQUIRE(integ.dt() == 1e-13);
}

// ---------------------------------------------------------------------------
// T2: one step (Zeeman only, macrospin) — GPU vs CPU
//
// Zeeman-only dynamics have an analytic solution (Larmor precession + damping).
// Comparing GPU and CPU verifies the G4+G5+G6 assembly.
// ---------------------------------------------------------------------------
TEST_CASE("RK4IntegratorGPU one step: Zeeman only vs CPU", "[integ][gpu]") {
    StructuredGrid g(4, 4, 4, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();
    const Real dt = 1e-13;

    Vec3 Hext{-24.6e3, 4.3e3, 0.0};

    VectorField3D m0(g);
    m0.set_uniform({0.9798, 0.2000, 0.0});
    m0.normalize();

    // CPU: Exchange + Demag + Zeeman
    EffectiveFieldSum heff_all;
    heff_all.add(std::make_shared<ExchangeField>());
    heff_all.add(std::make_shared<DemagField>(g));  // expensive but correct
    heff_all.add(std::make_shared<ZeemanField>(Hext));

    VectorField3D m_cpu2(g);
    for (Index i=0; i<g.size(); ++i) m_cpu2[i] = m0[i];
    RK4Integrator cpu2(dt);
    cpu2.step(m_cpu2, mat, heff_all);

    // GPU: same fields
    DemagFieldGPU    gpu_demag(g);
    ExchangeFieldGPU exch_gpu(g);
    ZeemanFieldGPU   zeeman_gpu(g, Hext);

    RK4IntegratorGPU gpu_integ(g, dt);
    gpu_integ.upload(m0);
    gpu_integ.step(mat, gpu_demag, exch_gpu, zeeman_gpu);
    VectorField3D m_gpu(g);
    gpu_integ.download(m_gpu);

    const double err = max_abs_diff(m_cpu2, m_gpu);
    INFO("max |GPU - CPU| = " << err);
    INFO("CPU[0] = (" << m_cpu2[0].x << ", " << m_cpu2[0].y << ", " << m_cpu2[0].z << ")");
    INFO("GPU[0] = (" << m_gpu[0].x  << ", " << m_gpu[0].y  << ", " << m_gpu[0].z  << ")");
    REQUIRE(err < micromag::gtol(1e-12));
}

// ---------------------------------------------------------------------------
// T3: 10 steps (SP#4-like, Exchange + Demag + Zeeman) — trajectory comparison
// ---------------------------------------------------------------------------
TEST_CASE("RK4IntegratorGPU 10 steps vs CPU", "[integ][gpu]") {
    // SP#4 setup: 200×50×1, 2.5nm cells
    StructuredGrid g(200, 50, 1, 2.5e-9, 2.5e-9, 3.0e-9);
    Material mat = Material::permalloy();
    const Real dt = 5e-14;   // 50 fs steps
    Vec3 Hext{-24.6e3, 4.3e3, 0.0};

    VectorField3D m0(g);
    m0.set_uniform({1.0, 0.1, 0.0});
    m0.normalize();

    // CPU reference
    EffectiveFieldSum heff_cpu;
    heff_cpu.add(std::make_shared<ExchangeField>());
    heff_cpu.add(std::make_shared<DemagField>(g));
    heff_cpu.add(std::make_shared<ZeemanField>(Hext));

    VectorField3D m_cpu(g);
    for (Index i=0; i<g.size(); ++i) m_cpu[i] = m0[i];
    RK4Integrator cpu(dt);
    for (int k=0; k<10; ++k) cpu.step(m_cpu, mat, heff_cpu);

    // GPU
    DemagFieldGPU    demag_gpu(g);
    ExchangeFieldGPU exch_gpu(g);
    ZeemanFieldGPU   zeeman_gpu(g, Hext);

    RK4IntegratorGPU gpu(g, dt);
    gpu.upload(m0);
    for (int k=0; k<10; ++k)
        gpu.step(mat, demag_gpu, exch_gpu, zeeman_gpu);

    VectorField3D m_gpu(g);
    gpu.download(m_gpu);

    const double err = max_abs_diff(m_cpu, m_gpu);
    INFO("10-step max |GPU - CPU| = " << err);
    INFO("CPU <mx> = " << [&](){ double s=0; for(Index i=0;i<g.size();++i) s+=m_cpu[i].x; return s/g.size(); }());
    INFO("GPU <mx> = " << [&](){ double s=0; for(Index i=0;i<g.size();++i) s+=m_gpu[i].x; return s/g.size(); }());
    REQUIRE(err < micromag::gtol(1e-10));
}

// ---------------------------------------------------------------------------
// Compensated state update (float32 slow-dynamics fix, 2026-11).
// (a) On SP#4 for 10 steps the compensated path matches the CPU reference
//     exactly as the plain path does.
// (b) A single spin at 45 deg precessing by ~1e-9 rad per step: in float32 the
//     per-step change of the O(1) components is below their round-off, so the
//     plain update stalls; the compensated update must track the float64 CPU
//     reference (5 % of the accumulated change). In the f64 build both pass.
// ---------------------------------------------------------------------------
TEST_CASE("RK4IntegratorGPU: compensated update matches CPU", "[integ][gpu]") {
    StructuredGrid g(200, 50, 1, 2.5e-9, 2.5e-9, 3.0e-9);
    Material mat = Material::permalloy();
    const Real dt = 5e-14;
    Vec3 Hext{-24.6e3, 4.3e3, 0.0};
    VectorField3D m0(g);
    m0.set_uniform({1.0, 0.1, 0.0});
    m0.normalize();
    EffectiveFieldSum heff_cpu;
    heff_cpu.add(std::make_shared<ExchangeField>());
    heff_cpu.add(std::make_shared<DemagField>(g));
    heff_cpu.add(std::make_shared<ZeemanField>(Hext));
    VectorField3D m_cpu(g);
    for (Index i = 0; i < g.size(); ++i) m_cpu[i] = m0[i];
    RK4Integrator cpu(dt);
    for (int k = 0; k < 10; ++k) cpu.step(m_cpu, mat, heff_cpu);

    DemagFieldGPU demag_gpu(g); ExchangeFieldGPU exch_gpu(g); ZeemanFieldGPU zeeman_gpu(g, Hext);
    RK4IntegratorGPU gpu(g, dt);
    gpu.set_compensated(true);
    REQUIRE(gpu.compensated());
    gpu.upload(m0);
    for (int k = 0; k < 10; ++k) gpu.step(mat, demag_gpu, exch_gpu, zeeman_gpu);
    VectorField3D m_gpu(g);
    gpu.download(m_gpu);
    REQUIRE(max_abs_diff(m_cpu, m_gpu) < micromag::gtol(1e-10));
}

TEST_CASE("RK4IntegratorGPU: compensated update resolves sub-round-off increments",
          "[integ][gpu]") {
    StructuredGrid g(1, 1, 1, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();
    mat.alpha = 0.0;
    const Real dt = 1e-13;
    const int nsteps = 10000;
    // omega = gamma0*mu0*H ~ 1e4 rad/s  ->  ~1e-9 rad per step
    const Vec3 Hext{0.0, 0.0, 1e4 / (constants::gamma_0 * constants::mu_0)};
    VectorField3D m0(g);
    m0.set_uniform({std::sqrt(0.5), std::sqrt(0.5), 0.0});

    EffectiveFieldSum heff_cpu;
    heff_cpu.add(std::make_shared<DemagField>(g));
    heff_cpu.add(std::make_shared<ZeemanField>(Hext));
    VectorField3D m_cpu(g);
    m_cpu[0] = m0[0];
    RK4Integrator cpu(dt);
    for (int k = 0; k < nsteps; ++k) cpu.step(m_cpu, mat, heff_cpu);
    const double change = std::abs(m_cpu[0].x - m0[0].x);
    REQUIRE(change > 1e-6);

    DemagFieldGPU demag_gpu(g); ExchangeFieldGPU exch_gpu(g); ZeemanFieldGPU zeeman_gpu(g, Hext);
    RK4IntegratorGPU gpu(g, dt);
    gpu.set_compensated(true);
    gpu.upload(m0);
    for (int k = 0; k < nsteps; ++k) gpu.step(mat, demag_gpu, exch_gpu, zeeman_gpu);
    VectorField3D m_gpu(g);
    gpu.download(m_gpu);
    INFO("CPU change " << change << "  GPU(comp) change " << std::abs(m_gpu[0].x - m0[0].x));
    REQUIRE(std::abs(m_gpu[0].x - m_cpu[0].x) < 0.05 * change);
    REQUIRE(std::abs(m_gpu[0].y - m_cpu[0].y) < 0.05 * change);

#ifdef MICROMAG_FLOAT32
    // Negative control: without compensation the float32 update stalls, so the
    // test above can only pass because of the compensated path.
    RK4IntegratorGPU plain(g, dt);
    plain.upload(m0);
    for (int k = 0; k < nsteps; ++k) plain.step(mat, demag_gpu, exch_gpu, zeeman_gpu);
    VectorField3D m_plain(g);
    plain.download(m_plain);
    INFO("GPU(plain f32) change " << std::abs(m_plain[0].x - m0[0].x));
    REQUIRE(std::abs(m_plain[0].x - m_cpu[0].x) > 0.5 * change);
#endif
}

// ---------------------------------------------------------------------------
// T4: fused local-field kernel == per-cell fallback path
//
// run_stage() takes a fast path that fuses Exchange+Zeeman+Anisotropy into one
// kernel when all three are in uniform-material mode, and a fallback path of
// three separate accumulate_gpu_ptr() kernels when any field carries per-cell
// data.  Both must produce identical physics.  We force the fallback path by
// attaching a MaterialField3D filled with the SAME uniform parameters (per-cell
// exchange uses the harmonic mean, which equals A for equal A), so any
// divergence here means the fused kernel dropped or mis-scaled a term.
// This pins the default hot path to the validated reference.
// ---------------------------------------------------------------------------
TEST_CASE("RK4IntegratorGPU: fused kernel matches per-cell fallback", "[integ][gpu]") {
    StructuredGrid g(16, 16, 1, 4e-9, 4e-9, 4e-9);
    Material mat = Material::permalloy();
    mat.K_uniaxial = 5e5;            // exercise the fused 1st-order anisotropy term
    mat.Ku2        = 2e5;            // exercise the fused 2nd-order (Ku2) term
    mat.easy_axis  = {0.0, 0.0, 1.0};
    const Real dt = 5e-14;
    const Vec3 Hext{-30e3, 8e3, 2e3};

    VectorField3D m0(g);
    m0.set_vortex(32e-9, 32e-9, 4.0);
    m0.normalize();

    // Path A — fused kernel (all fields uniform)
    DemagFieldGPU              demag_a(g);
    ExchangeFieldGPU           exch_a(g);
    ZeemanFieldGPU             zeeman_a(g, Hext);
    UniaxialAnisotropyFieldGPU aniso_a(g);
    RK4IntegratorGPU gpu_a(g, dt);
    gpu_a.upload(m0);
    for (int k = 0; k < 5; ++k)
        gpu_a.step(mat, demag_a, exch_a, zeeman_a, &aniso_a);
    VectorField3D m_fused(g);
    gpu_a.download(m_fused);

    // Path B — per-cell fallback (uniform values → identical physics)
    MaterialField3D matf(g, mat);
    DemagFieldGPU              demag_b(g);
    ExchangeFieldGPU           exch_b(g);
    ZeemanFieldGPU             zeeman_b(g, Hext);
    UniaxialAnisotropyFieldGPU aniso_b(g);
    exch_b.set_material_field(matf);
    aniso_b.set_material_field(matf);
    REQUIRE(exch_b.has_material_field());
    REQUIRE(aniso_b.has_material_field());
    RK4IntegratorGPU gpu_b(g, dt);
    gpu_b.upload(m0);
    for (int k = 0; k < 5; ++k)
        gpu_b.step(mat, demag_b, exch_b, zeeman_b, &aniso_b);
    VectorField3D m_fallback(g);
    gpu_b.download(m_fallback);

    const double err = max_abs_diff(m_fused, m_fallback);
    INFO("fused vs fallback max |dm| = " << err);
    REQUIRE(err < micromag::gtol(1e-6));
}

#endif // MICROMAG_CUDA
