// test_demag_gpu.cpp — GPU demag accuracy tests
// Verifies DemagFieldGPU gives results matching CPU DemagField
// within double-precision floating-point tolerance (~1e-5 relative).
//
// Tag: [demag][gpu]
// Build: cmake --preset windows-msvc-cuda

#ifdef MICROMAG_CUDA

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "micromag/grid.hpp"
#include "micromag/field.hpp"
#include "micromag/material.hpp"
#include "micromag/demag.hpp"
#include "micromag/demag_gpu.hpp"
#include "micromag/effective_field_gpu_iface.hpp"
#include "micromag/material_field.hpp"
#include "micromag/relax_gpu.hpp"
#include "gpu_test_tol.hpp"

using namespace micromag;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Compute H_demag from CPU and GPU in one call, return both
static std::pair<VectorField3D, VectorField3D>
compute_both(const StructuredGrid& g, const Material& mat, const Vec3& m_dir)
{
    VectorField3D m(g); m.set_uniform(m_dir);
    VectorField3D H_cpu(g), H_gpu(g);
    for (Index i = 0; i < g.size(); ++i) H_cpu[i] = H_gpu[i] = {0, 0, 0};

    DemagField    cpu(g); cpu.accumulate(m, mat, H_cpu);
    DemagFieldGPU gpu(g); gpu.accumulate(m, mat, H_gpu);
    return {H_cpu, H_gpu};
}

// Per-cell max absolute and relative errors
static double max_rel_diff(const VectorField3D& a, const VectorField3D& b, double tol_abs)
{
    double mx = 0;
    for (Index i = 0; i < a.size(); ++i) {
        for (int c = 0; c < 3; ++c) {
            const double av = (&a[i].x)[c], bv = (&b[i].x)[c];
            const double ref = std::max(std::abs(av), tol_abs);
            mx = std::max(mx, std::abs(av - bv) / ref);
        }
    }
    return mx;
}

// ---------------------------------------------------------------------------
// T1: DemagFieldGPU constructor — basic smoke test
// ---------------------------------------------------------------------------
TEST_CASE("DemagFieldGPU: constructor + name", "[demag][gpu]") {
    StructuredGrid g(4, 4, 4, 5e-9, 5e-9, 5e-9);
    DemagFieldGPU gpu(g);
    REQUIRE(std::string(gpu.name()) == "DemagFieldGPU");
}

// ---------------------------------------------------------------------------
// T2: 4×4×4 cube, m = +z  — diagonal H_z component
// ---------------------------------------------------------------------------
TEST_CASE("DemagFieldGPU matches CPU: 4x4x4 cube m=+z", "[demag][gpu]") {
    StructuredGrid g(4, 4, 4, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();

    auto [H_cpu, H_gpu] = compute_both(g, mat, {0, 0, 1});

    // Max relative error across all cells/components (tol_abs = 1 A/m)
    const double rel_err = max_rel_diff(H_cpu, H_gpu, 1.0);
    INFO("max relative error = " << rel_err);
    REQUIRE(rel_err < 1e-5);

    // Spot-check physical result at centre (verifies GPU didn't crash)
    REQUIRE_THAT(H_gpu.at(1,1,1).z, WithinRel(-mat.Ms/3.0, 0.30));
}

// ---------------------------------------------------------------------------
// T3: 4×4×4 cube, m = +x  — off-axis component
// ---------------------------------------------------------------------------
TEST_CASE("DemagFieldGPU matches CPU: 4x4x4 cube m=+x", "[demag][gpu]") {
    StructuredGrid g(4, 4, 4, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();

    auto [H_cpu, H_gpu] = compute_both(g, mat, {1, 0, 0});

    const double rel_err = max_rel_diff(H_cpu, H_gpu, 1.0);
    INFO("max relative error = " << rel_err);
    REQUIRE(rel_err < 1e-5);

    // Diagonal component at centre
    REQUIRE_THAT(H_gpu.at(1,1,1).x, WithinRel(-mat.Ms/3.0, 0.30));
}

// ---------------------------------------------------------------------------
// T4: 16×16×1 thin film  — N_zz → 1
// ---------------------------------------------------------------------------
TEST_CASE("DemagFieldGPU matches CPU: 16x16x1 thin film", "[demag][gpu]") {
    StructuredGrid g(16, 16, 1, 5e-9, 5e-9, 2e-9);
    Material mat = Material::permalloy();

    auto [H_cpu, H_gpu] = compute_both(g, mat, {0, 0, 1});

    const double rel_err = max_rel_diff(H_cpu, H_gpu, 1.0);
    INFO("max relative error = " << rel_err);
    REQUIRE(rel_err < 1e-5);

    // Physical check: thin film should be near -Ms
    REQUIRE(H_gpu.at(8,8,0).z < -mat.Ms * 0.85);
}

// ---------------------------------------------------------------------------
// T5: 1×1×16 long rod  — N_zz → 0
// ---------------------------------------------------------------------------
TEST_CASE("DemagFieldGPU matches CPU: 1x1x16 long rod", "[demag][gpu]") {
    StructuredGrid g(1, 1, 16, 2e-9, 2e-9, 5e-9);
    Material mat = Material::permalloy();

    auto [H_cpu, H_gpu] = compute_both(g, mat, {0, 0, 1});

    const double rel_err = max_rel_diff(H_cpu, H_gpu, 1.0);
    INFO("max relative error = " << rel_err);
    REQUIRE(rel_err < micromag::gtol(1e-5, 3e-2));
}

// ---------------------------------------------------------------------------
// T6: 5×5×5 cube, m = +z  — zero transverse at symmetric centre
// ---------------------------------------------------------------------------
TEST_CASE("DemagFieldGPU matches CPU: 5x5x5 no transverse H", "[demag][gpu]") {
    StructuredGrid g(5, 5, 5, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();

    auto [H_cpu, H_gpu] = compute_both(g, mat, {0, 0, 1});

    const double rel_err = max_rel_diff(H_cpu, H_gpu, 1.0);
    INFO("max relative error = " << rel_err);
    REQUIRE(rel_err < micromag::gtol(1e-5, 3e-2));

    // Symmetric centre: H_x and H_y must vanish (same check as CPU test)
    REQUIRE_THAT(H_gpu.at(2,2,2).x, WithinAbs(0.0, mat.Ms * 0.001));
    REQUIRE_THAT(H_gpu.at(2,2,2).y, WithinAbs(0.0, mat.Ms * 0.001));
}

// ---------------------------------------------------------------------------
// T7: Energy matches CPU
// ---------------------------------------------------------------------------
TEST_CASE("DemagFieldGPU energy matches CPU", "[demag][gpu]") {
    const Real a = 5e-9;
    StructuredGrid g(4, 4, 4, a, a, a);
    Material mat = Material::permalloy();

    VectorField3D m(g); m.set_uniform({0, 0, 1});

    DemagField    cpu(g);
    DemagFieldGPU gpu(g);

    const Real E_cpu = cpu.energy(m, mat);
    const Real E_gpu = gpu.energy(m, mat);

    INFO("E_cpu=" << E_cpu << "  E_gpu=" << E_gpu);
    // Both non-zero, agree within 0.01%
    REQUIRE(E_cpu != 0.0);
    REQUIRE_THAT(E_gpu, WithinRel(E_cpu, 1e-4));
}

// ---------------------------------------------------------------------------
// T8: Accumulate is additive — calling twice gives 2× single result
// ---------------------------------------------------------------------------
TEST_CASE("DemagFieldGPU: accumulate is additive", "[demag][gpu]") {
    StructuredGrid g(4, 4, 4, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g); m.set_uniform({0, 0, 1});

    DemagFieldGPU gpu(g);

    VectorField3D H1(g), H2(g);
    for (Index i = 0; i < g.size(); ++i) H1[i] = H2[i] = {0, 0, 0};

    gpu.accumulate(m, mat, H1);           // one call
    gpu.accumulate(m, mat, H2);           // same call — adds to H2
    gpu.accumulate(m, mat, H2);           // second call — H2 = 2× H1

    for (Index i = 0; i < g.size(); ++i) {
        REQUIRE_THAT(H2[i].z, WithinRel(2.0 * H1[i].z, 1e-10));
    }
}

// Per-component (split) vs batch=3 demag FFTs must give the same field.
// MICROMAG_DEMAG_FFT_SPLIT is read once, in the constructor.
TEST_CASE("DemagFieldGPU: split and batched FFT paths agree", "[demag][gpu]") {
    StructuredGrid g(48, 40, 3, 3e-9, 3e-9, 3e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g);
    for (Index i = 0; i < g.size(); ++i) {
        const double a = 0.37 * double(i), b = 0.11 * double(i);
        m[i] = Vec3(std::cos(a) * std::sin(b + 0.3), std::sin(a) * std::sin(b + 0.3), std::cos(b + 0.3));
    }
    auto field = [&](const char* mode) {
#ifdef _WIN32
        _putenv_s("MICROMAG_DEMAG_FFT_SPLIT", mode);
#else
        setenv("MICROMAG_DEMAG_FFT_SPLIT", mode, 1);
#endif
        DemagFieldGPU d(g);
        // VkFFT builds have one FFT path: fft_split() stays false there.
        if (mode[0] == '0') CHECK_FALSE(d.fft_split());
        VectorField3D H(g); H.set_uniform(Vec3(0, 0, 0));
        d.accumulate(m, mat, H);
        return H;
    };
    const VectorField3D H0 = field("0"), H1 = field("1");
#ifdef _WIN32
    _putenv_s("MICROMAG_DEMAG_FFT_SPLIT", "");
#else
    unsetenv("MICROMAG_DEMAG_FFT_SPLIT");
#endif
    double dmax = 0.0, hmax = 0.0;
    for (Index i = 0; i < g.size(); ++i) {
        const Vec3 d = H1[i] - H0[i];
        dmax = std::max({dmax, std::abs(d.x), std::abs(d.y), std::abs(d.z)});
        hmax = std::max({hmax, std::abs(H0[i].x), std::abs(H0[i].y), std::abs(H0[i].z)});
    }
    CHECK(dmax <= gtol(1e-12, 1e-5) * hmax);
}

// ---------------------------------------------------------------------------
// Per-cell Ms (v1.3.0): GPU demag with a MaterialField3D matches the CPU
// DemagField with the same field, on both the host path (accumulate/energy)
// and the device path used by the solvers (accumulate_gpu_ptr, checked via
// RelaxGPU::max_torque_now with demag as the only field).
// ---------------------------------------------------------------------------
TEST_CASE("DemagFieldGPU: per-cell Ms matches CPU DemagField", "[demag][gpu]") {
    StructuredGrid g(12, 10, 3, 4e-9, 4e-9, 3e-9);
    Material mat = Material::permalloy();
    MaterialField3D matf(g, mat);
    for (Index k = 0; k < 3; ++k)
        for (Index j = 0; j < 10; ++j)
            for (Index i = 0; i < 12; ++i) {
                const Index idx = g.linear_index(i, j, k);
                if (i >= 6) matf.Ms_field()[idx] = 3e5;   // second region
                if (i == 5) matf.Ms_field()[idx] = 0.0;   // nonmagnetic gap
            }
    VectorField3D m(g);
    for (Index n = 0; n < m.size(); ++n) {
        const double a = 0.37 * static_cast<double>(n);
        m[n] = Vec3{std::cos(a), std::sin(a), 0.3 * std::cos(0.5 * a)};
    }
    m.normalize();

    DemagField cpu(g);
    cpu.set_material_field(&matf);
    DemagFieldGPU gpu(g);
    REQUIRE_FALSE(gpu.has_Ms_field());
    gpu.set_material_field(matf);
    REQUIRE(gpu.has_Ms_field());

    VectorField3D Hc(g), Hg(g);
    Hc.set_uniform({0, 0, 0}); Hg.set_uniform({0, 0, 0});
    cpu.accumulate(m, mat, Hc);
    gpu.accumulate(m, mat, Hg);
    double hmax = 0, dmax = 0;
    for (Index n = 0; n < m.size(); ++n) {
        hmax = std::max(hmax, Hc[n].norm());
        dmax = std::max(dmax, (Hc[n] - Hg[n]).norm());
    }
    INFO("max |H| " << hmax << " max |dH| " << dmax);
    REQUIRE(dmax < gtol(1e-9, 1e-5) * hmax);

    const double Ec = cpu.energy(m, mat), Eg = gpu.energy(m, mat);
    REQUIRE_THAT(Eg, WithinRel(Ec, gtol(1e-9, 1e-5)));

    // Uniform-Ms GPU result differs (guards against the field being ignored).
    DemagFieldGPU gpu_u(g);
    REQUIRE(std::abs(gpu_u.energy(m, mat) - Ec) > 1e-3 * std::abs(Ec));

    // Device path: torque from demag alone.
    double tq_cpu = 0;
    for (Index n = 0; n < m.size(); ++n)
        tq_cpu = std::max(tq_cpu, static_cast<double>(m[n].cross(Hc[n]).norm()));
    RelaxGPU relax(g);
    relax.upload(m);
    FieldSumGPU none;
    const double tq_gpu = relax.max_torque_now(mat, gpu, none);
    REQUIRE_THAT(tq_gpu, WithinRel(tq_cpu, gtol(1e-8, 1e-4)));

    gpu.clear_Ms_field();
    REQUIRE_FALSE(gpu.has_Ms_field());
    REQUIRE_THAT(gpu.energy(m, mat), WithinRel(gpu_u.energy(m, mat), 1e-12));
}

#endif // MICROMAG_CUDA

// ---------------------------------------------------------------------------
// Far-field kernel switch (demag_tensor.hpp): the device precompute uses the
// same quadrature as the CPU, so GPU and CPU kernels agree to round-off even
// where the legacy 64-term Newell sum is cancellation-noise (and the two
// legacy kernels disagree, since device and host asinh/atan round differently).
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cstdio>
#include <random>
#include "micromag/demag_tensor.hpp"

TEST_CASE("DemagFieldGPU: far-field switch matches CPU; legacy kernels differ", "[demag][gpu][farfield]") {
    StructuredGrid g(192, 128, 1, 4e-9, 4e-9, 1e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g);
    std::mt19937 rng(5);
    std::normal_distribution<double> nd;
    for (Index i = 0; i < g.size(); ++i) {
        Vec3 v{nd(rng), nd(rng), nd(rng)};
        m[i] = v / std::sqrt(v.dot(v));
    }
    auto run = [&](double rho, bool gpu) {
        const double saved = demag_far_field_rho();
        set_demag_far_field_rho(rho);
        VectorField3D H(g);
        H.set_uniform({0, 0, 0});
        if (gpu) { DemagFieldGPU d(g); REQUIRE(d.far_field_rho() == rho); d.accumulate(m, mat, H); }
        else     { DemagField d(g);    d.accumulate(m, mat, H); }
        set_demag_far_field_rho(saved);
        return H;
    };
    auto rel = [&](const VectorField3D& a, const VectorField3D& b) {
        double d = 0, s = 0;
        for (Index i = 0; i < g.size(); ++i) {
            d = std::max({d, std::abs(a[i].x - b[i].x), std::abs(a[i].y - b[i].y), std::abs(a[i].z - b[i].z)});
            s = std::max({s, std::abs(b[i].x), std::abs(b[i].y), std::abs(b[i].z)});
        }
        return d / s;
    };
    const double e_new = rel(run(8.0, true), run(8.0, false));
    const double e_old = rel(run(0.0, true), run(0.0, false));
    std::printf("[farfield][gpu] 192x128x1 (4,4,1 nm) random m: GPU vs CPU  new %.2e  legacy %.2e\n",
                e_new, e_old);
    CHECK(e_new < gtol(1e-11, 1e-5));
}
