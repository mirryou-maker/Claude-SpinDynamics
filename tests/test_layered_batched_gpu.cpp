// test_layered_batched_gpu.cpp — replica batching (BatchedLLGGPU /
// BatchedDemagGPU) on layered grids (per-layer thickness t_k along z).
//
// (i)   R = 1 batched layered run == single-replica DepondtMertensGPU on the
//       same layered grid (ExchangeFieldGPU flux form + DemagFieldGPU layered)
// (ii)  equal-thickness layered grid == uniform grid (bitwise), and the layered
//       demag engine forced on a uniform grid == the uniform engine (round-off)
// (iii) batched layered demag == LayeredDemagFieldGPU per replica
// (iv)  per-layer thermal sigma ratio sqrt(t_1/t_0)
// (v)   layered MTJ-like free layer P_sw(J), R = 256, vs the uniform grid with the
//       SAME number of z layers (finite-T results depend on the z mode count)
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "gpu_test_tol.hpp"
#include "micromag/batched_demag_gpu.hpp"
#include "micromag/batched_llg_gpu.hpp"
#include "micromag/demag_gpu.hpp"
#include "micromag/demag_gpu_iface.hpp"
#include "micromag/demag_layered_gpu.hpp"
#include "micromag/depondt_integrator_gpu.hpp"
#include "micromag/exchange_gpu.hpp"
#include "micromag/field.hpp"
#include "micromag/field_kernels_gpu.hpp"
#include "micromag/grid.hpp"
#include "micromag/material.hpp"

using namespace micromag;

namespace {

constexpr Real kMs = 8e5, kK = 3e5, kAlpha = 0.1, kA = 1.3e-11, kDt = 1e-14;
const Vec3 kH{3e3, -2e3, 1e4};

// P_sw(J) sweep points for test (v): bracket the 0.3 ns switching threshold
// (layered tuning run: P_sw = 0.00 / 0.03 / 0.42 at J = 2e11 / 4e11 / 8e11).
constexpr double PSW_J_LO = 5.0e11, PSW_J_MID = 8.0e11, PSW_J_HI = 1.2e12;

Material material() {
    Material mat;
    mat.Ms = kMs; mat.K_uniaxial = kK; mat.alpha = kAlpha;
    mat.A_exchange = kA; mat.easy_axis = Vec3{0, 0, 1};
    return mat;
}

BatchedLLGConfig config() {
    BatchedLLGConfig c;
    c.Ms = kMs; c.alpha = kAlpha; c.A = kA; c.K1 = kK;
    c.easy = Vec3{0, 0, 1}; c.H_ext = kH;
    return c;
}

// Smoothly varying initial state (different per replica r).
Vec3 m0_cell(const StructuredGrid& g, Index idx, int r) {
    const Index nxy = g.nx() * g.ny();
    const Index i = idx % g.nx(), j = (idx / g.nx()) % g.ny(), k = idx / nxy;
    const double th = 0.4 + 0.15 * i - 0.1 * j + 0.2 * k + 0.3 * r;
    const double ph = 0.7 * i + 0.3 * j - 0.5 * k + 1.1 * r;
    return Vec3{std::sin(th) * std::cos(ph), std::sin(th) * std::sin(ph), std::cos(th)};
}

std::vector<double> state_of(const StructuredGrid& g, int R) {
    const Index N = g.size();
    std::vector<double> st(static_cast<size_t>(R) * 3 * N);
    for (int r = 0; r < R; ++r)
        for (Index i = 0; i < N; ++i) {
            const Vec3 v = m0_cell(g, i, r);
            double* b = st.data() + static_cast<size_t>(r) * 3 * N;
            b[i] = v.x; b[N + i] = v.y; b[2 * N + i] = v.z;
        }
    return st;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
    return d;
}

}  // namespace

TEST_CASE("Layered batched (i): R=1 reproduces DepondtMertensGPU on a layered grid",
          "[gpu][layered][batched]") {
    const StructuredGrid g(6, 5, 2e-9, 2.5e-9, {1e-9, 3e-9, 2e-9});
    const Index N = g.size();
    const int nsteps = 1000;
    const Material mat = material();
    for (bool with_demag : {false, true}) {
        VectorField3D m0(g);
        for (Index i = 0; i < N; ++i) m0[i] = m0_cell(g, i, 0);

        ExchangeFieldGPU exch(g);
        UniaxialAnisotropyFieldGPU ani(g);
        ZeemanFieldGPU zee(g, kH);
        FieldSumGPU fields; fields.add(exch); fields.add(ani); fields.add(zee);
        ZeroDemagGPU zero;
        DemagFieldGPU demag(g);
        REQUIRE(demag.is_layered());
        DepondtMertensGPU ref(g, kDt);
        ref.upload(m0);
        for (int k = 0; k < nsteps; ++k)
            ref.step(mat, with_demag ? static_cast<IDemagGPU&>(demag) : zero, fields, 0.0);
        VectorField3D mr(g);
        ref.download(mr);

        BatchedLLGGPU b(1, g, config(), kDt, 3u);
        if (with_demag) b.enable_demag();
        b.set_J({0.0});
        b.set_T({0.0});
        b.set_state(state_of(g, 1));
        b.run(nsteps);
        const auto got = b.get_state();
        double d = 0;
        for (Index i = 0; i < N; ++i)
            d = std::max({d, std::abs(got[i] - mr[i].x), std::abs(got[N + i] - mr[i].y),
                          std::abs(got[2 * N + i] - mr[i].z)});
        INFO("demag=" << with_demag << " max|dm| after " << nsteps << " steps = " << d);
        std::printf("[layered][batched] (i) R=1 vs Depondt, demag=%d: max|dm| %.2e\n",
                    int(with_demag), d);
        REQUIRE(d <= (with_demag ? gtol(1e-11, 2e-3) : gtol(1e-12, 1e-4)));
    }
}

TEST_CASE("Layered batched (ii): equal thickness == uniform; forced layered demag engine",
          "[gpu][layered][batched]") {
    const int R = 3, nsteps = 500;
    const StructuredGrid gu(7, 6, 3, 2e-9, 2e-9, 1.5e-9);
    const StructuredGrid ge(7, 6, 2e-9, 2e-9, {1.5e-9, 1.5e-9, 1.5e-9});
    REQUIRE(ge.is_uniform_z());   // equal layers → uniform grid by construction
    auto run = [&](const StructuredGrid& g, bool force_layered) {
        BatchedLLGGPU b(R, g, config(), kDt, 5u);
        b.enable_demag(force_layered);
        b.set_J({0.0, 0.0, 0.0});
        b.set_T({0.0, 0.0, 0.0});
        b.set_state(state_of(g, R));
        b.run(nsteps);
        return b.get_state();
    };
    const auto su = run(gu, false), se = run(ge, false), sl = run(gu, true);
    const double d_eq = max_abs_diff(su, se), d_lay = max_abs_diff(su, sl);
    std::printf("[layered][batched] (ii) equal-thickness vs uniform %.2e; "
                "forced layered demag vs uniform engine %.2e\n", d_eq, d_lay);
    CHECK(d_eq == 0.0);
    CHECK(d_lay <= gtol(1e-11, 2e-3));
}

TEST_CASE("Layered batched (iii): batched layered demag == LayeredDemagFieldGPU per replica",
          "[gpu][layered][batched]") {
    const int R = 4;
    const StructuredGrid g(9, 7, 2e-9, 3e-9, {0.6e-9, 2e-9, 1e-9, 3e-9});
    const Index N = g.size();
    const Material mat = material();
    BatchedDemagGPU bd(g, R);
    REQUIRE(bd.is_layered());
    const auto st = state_of(g, R);
    const auto Hb = bd.field_host(st, kMs);
    LayeredDemagFieldGPU single(g);
    double dmax = 0, hmax = 0;
    for (int r = 0; r < R; ++r) {
        VectorField3D m(g), H(g);
        H.set_uniform({0, 0, 0});
        const double* b = st.data() + static_cast<size_t>(r) * 3 * N;
        for (Index i = 0; i < N; ++i) m[i] = Vec3{b[i], b[N + i], b[2 * N + i]};
        single.accumulate(m, mat, H);
        const double* h = Hb.data() + static_cast<size_t>(r) * 3 * N;
        for (Index i = 0; i < N; ++i) {
            dmax = std::max({dmax, std::abs(h[i] - H[i].x), std::abs(h[N + i] - H[i].y),
                             std::abs(h[2 * N + i] - H[i].z)});
            hmax = std::max({hmax, std::abs(H[i].x), std::abs(H[i].y), std::abs(H[i].z)});
        }
    }
    std::printf("[layered][batched] (iii) batched vs single layered demag: max|dH|/max|H| %.2e\n",
                dmax / hmax);
    CHECK(dmax / hmax <= gtol(1e-15, 1e-6));
}

TEST_CASE("Layered batched (iv): per-layer thermal sigma ~ 1/sqrt(t_k)", "[gpu][layered][batched]") {
    // Independent cells (A = K = H = 0, no demag), m = +z, one step: the
    // transverse change dm_x = gp*sqrt(1+alpha^2)*sigma_k*dt*eta per cell.
    const int R = 64;
    const double t0 = 1e-9, t1 = 3e-9;
    const StructuredGrid g(16, 16, 2e-9, 2e-9, {t0, t1});
    BatchedLLGConfig c;
    c.Ms = kMs; c.alpha = kAlpha; c.A = 0; c.K1 = 0; c.H_ext = Vec3{0, 0, 0};
    BatchedLLGGPU b(R, g, c, kDt, 99u);
    b.set_J(std::vector<double>(R, 0.0));
    b.set_T(std::vector<double>(R, 300.0));
    b.set_uniform(0, 0, 1);
    b.run(1);
    const auto st = b.get_state();
    const Index N = g.size(), nxy = g.nx() * g.ny();
    double s2[2] = {0, 0};
    long cnt[2] = {0, 0};
    for (int r = 0; r < R; ++r)
        for (Index i = 0; i < N; ++i) {
            const int k = static_cast<int>(i / nxy);
            const double mx = st[static_cast<size_t>(r) * 3 * N + i];
            s2[k] += mx * mx; ++cnt[k];
        }
    const double ratio = std::sqrt(s2[0] / cnt[0]) / std::sqrt(s2[1] / cnt[1]);
    std::printf("[layered][batched] (iv) thermal std ratio layer(1nm)/layer(3nm) = %.4f "
                "(theory %.4f, 1-sigma sampling ~%.1f%%)\n", ratio, std::sqrt(t1 / t0),
                100.0 / std::sqrt(double(cnt[0])));
    CHECK(std::abs(ratio / std::sqrt(t1 / t0) - 1.0) < 0.04);   // 16384 samples/layer: ~0.8% 1-sigma
}

TEST_CASE("Layered batched (v): MTJ-like free layer P_sw(J) layered vs uniform, same nz",
          "[gpu][layered][batched][psw][.slow]") {
    // Perpendicular free layer 12x12 nm^2, 3 nm thick, demag on, T = 300 K,
    // Slonczewski STT with p = +z: in this engine J > 0 destabilises m = +z
    // (NB30 convention). Layered (1, 2) nm vs a uniform 1.5 nm grid: both have
    // TWO z layers. Finite-temperature P_sw is NOT mesh-converged in z (each
    // extra layer adds thermal modes that soften the effective barrier; the
    // uniform 3 / 1.5 / 1 / 0.5 nm curves widen monotonically, see
    // docs/design/layered_z_demag.md §3.2), so the meaningful reference for a
    // layered grid is the uniform grid with the same layer count; the earlier
    // comparison against uniform 1 nm x 3 measured that mesh dependence, not an
    // error (T = 0 switching times agree for all meshes). R = 256 per J.
    // [.slow]: ~20 s per run on an idle GPU, minutes on a shared one.
    const int R = 256;
    const double dxy = 3e-9;
    const StructuredGrid gl(4, 4, dxy, dxy, {1e-9, 2e-9});
    const StructuredGrid gf(4, 4, 2, dxy, dxy, 1.5e-9);
    BatchedLLGConfig c;
    c.Ms = 1.0e6; c.alpha = 0.05; c.A = 1.5e-11; c.K1 = 2.8e5;   // K_eff ~ 6e4 J/m^3 (PMA)
    c.easy = Vec3{0, 0, 1}; c.H_ext = Vec3{0, 0, 0};
    c.d_free = 3e-9; c.P = 0.6; c.Lambda = 1.0; c.beta = 0.0;
    c.p = Vec3{0, 0, 1};
    const double dt = 1e-14;
    const int nsteps = 30000;   // 0.3 ns
    const std::vector<double> Js = {PSW_J_LO, PSW_J_MID, PSW_J_HI};
    auto psw = [&](const StructuredGrid& g, double J, unsigned seed) {
        BatchedLLGGPU b(R, g, c, dt, seed);
        b.enable_demag();
        b.set_J(std::vector<double>(R, J));
        b.set_T(std::vector<double>(R, 300.0));
        b.set_uniform(0, 0, 1);
        b.run(nsteps);
        const auto avg = b.get_avg_m();
        int n = 0;
        for (int r = 0; r < R; ++r) n += (avg[static_cast<size_t>(r) * 3 + 2] < 0.0);
        return double(n) / R;
    };
    double worst_z = 0;
    std::vector<double> pl, pf;
    for (double J : Js) {
        const double a = psw(gl, J, 101u), f = psw(gf, J, 202u);
        pl.push_back(a); pf.push_back(f);
        const double p = 0.5 * (a + f);
        const double se = std::sqrt(std::max(p * (1 - p), 0.25 / R) * 2.0 / R);
        worst_z = std::max(worst_z, std::abs(a - f) / se);
        std::printf("[layered][batched] (v) J=%.3g A/m^2: P_sw layered %.3f, uniform 1.5nm %.3f"
                    "  (|diff|/se = %.2f)\n", J, a, f, std::abs(a - f) / se);
    }
    CHECK(worst_z < 3.5);
    // The sweep must actually cross the switching threshold (non-trivial test).
    CHECK(pl.front() < pl.back());
    CHECK(pf.front() < pf.back());
}
