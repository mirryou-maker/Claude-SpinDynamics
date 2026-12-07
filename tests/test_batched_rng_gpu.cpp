// Regression for the v1.1.1 thermal-noise erratum: the batched engines used
// Philox offset = step, but one draw of 3 normals spans 8 32-bit outputs, so
// consecutive steps overlapped and the x-noise of step k+4 was the z-noise of
// step k. Probe: free spins (no field, no anisotropy, J = 0) start at m = +y,
// where the thermal torque maps H_z -> dm_x and H_x -> dm_z. Per-step
// increments are recorded for many replicas/cells; dm_x(k) and dm_z(k+lag)
// must be uncorrelated for every lag (the buggy stream gave corr ~ -1 at lag 4),
// their SQUARES must be uncorrelated too (an offset stride of 3 shares 32-bit
// words between steps k and k+2: no linear correlation, but corr of squares
// -0.059), and the x/z increment variances must agree (isotropic noise).
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

#include "micromag/batched_llg_gpu.hpp"
#include "micromag/batched_macrospin_gpu.hpp"
#include "micromag/demag_gpu_iface.hpp"
#include "micromag/depondt_integrator_gpu.hpp"
#include "micromag/field.hpp"
#include "micromag/effective_field_gpu_iface.hpp"
#include "micromag/material.hpp"
#include "micromag/grid.hpp"

using namespace micromag;

namespace {

constexpr int kSteps = 10;

// inc[k][s] = (dmx, dmz) of sample s at step k. Returns max |corr| over all
// (k, k+lag) pairs with lag 0..kSteps-1 between dmx and dmz, and also between
// dmx(k) and dmx(k+lag>0), dmz(k) and dmz(k+lag>0).
struct Stats { double max_corr; double max_sqcorr; double var_ratio; };

Stats analyse(const std::vector<std::vector<double>>& dx,
              const std::vector<std::vector<double>>& dz) {
    const size_t S = dx[0].size();
    auto corr = [&](const std::vector<double>& a, const std::vector<double>& b) {
        double sab = 0, saa = 0, sbb = 0;
        for (size_t s = 0; s < S; ++s) { sab += a[s]*b[s]; saa += a[s]*a[s]; sbb += b[s]*b[s]; }
        return sab / std::sqrt(saa * sbb);
    };
    auto sq = [&](const std::vector<double>& a) {
        double m = 0;
        for (double v : a) m += v * v;
        m /= double(S);
        std::vector<double> o(S);
        for (size_t s = 0; s < S; ++s) o[s] = a[s] * a[s] - m;
        return o;
    };
    std::vector<std::vector<double>> qx, qz;
    for (int k = 0; k < kSteps; ++k) { qx.push_back(sq(dx[k])); qz.push_back(sq(dz[k])); }
    double worst = 0, worst_sq = 0, vx = 0, vz = 0;
    for (int k = 0; k < kSteps; ++k) {
        for (size_t s = 0; s < S; ++s) { vx += dx[k][s]*dx[k][s]; vz += dz[k][s]*dz[k][s]; }
        for (int l = k; l < kSteps; ++l) {
            worst = std::max(worst, std::abs(corr(dx[k], dz[l])));
            worst = std::max(worst, std::abs(corr(dz[k], dx[l])));
            worst_sq = std::max(worst_sq, std::abs(corr(qx[k], qz[l])));
            worst_sq = std::max(worst_sq, std::abs(corr(qz[k], qx[l])));
            if (l > k) {
                worst = std::max(worst, std::abs(corr(dx[k], dx[l])));
                worst = std::max(worst, std::abs(corr(dz[k], dz[l])));
                worst_sq = std::max(worst_sq, std::abs(corr(qx[k], qx[l])));
                worst_sq = std::max(worst_sq, std::abs(corr(qz[k], qz[l])));
            }
        }
    }
    return {worst, worst_sq, vx / vz};
}

}  // namespace

TEST_CASE("BatchedMacrospinGPU thermal noise: no cross-step x-z correlation", "[gpu][batched][rng]") {
    const int R = 100000;
    BatchedMacrospinConfig c;
    c.K1 = 0.0; c.alpha = 0.01; c.H_ext = {0, 0, 0};
    BatchedMacrospinGPU b(R, c, 1e-14, 777u);
    b.set_J(std::vector<double>(R, 0.0));
    b.set_T(std::vector<double>(R, 300.0));
    std::vector<double> m0(3 * R, 0.0);
    for (int r = 0; r < R; ++r) m0[3*r + 1] = 1.0;
    b.set_state(m0);
    std::vector<std::vector<double>> dx(kSteps, std::vector<double>(R)), dz = dx;
    auto prev = b.get_state();
    for (int k = 0; k < kSteps; ++k) {
        b.run(1);
        const auto cur = b.get_state();
        for (int r = 0; r < R; ++r) {
            dx[k][r] = cur[3*r + 0] - prev[3*r + 0];
            dz[k][r] = cur[3*r + 2] - prev[3*r + 2];
        }
        prev = cur;
    }
    const Stats st = analyse(dx, dz);
    INFO("max|corr|=" << st.max_corr << " max|corr(sq)|=" << st.max_sqcorr
         << " var_x/var_z=" << st.var_ratio);
    // noise floor 1/sqrt(R) ~ 3e-3; stride 1 gave ~1 at lag 4.
    REQUIRE(st.max_corr < 0.05);
    REQUIRE(st.max_sqcorr < 0.035);   // stride 3 gives 0.059; floor ~0.004
    REQUIRE(std::abs(st.var_ratio - 1.0) < 0.05);
}

TEST_CASE("BatchedLLGGPU thermal noise: no cross-step x-z correlation", "[gpu][batched][rng]") {
    const int R = 256, nx = 16, ny = 16, N = nx * ny;
    StructuredGrid g(nx, ny, 1, 2e-9, 2e-9, 1e-9);
    BatchedLLGConfig c;
    c.A = 0.0; c.K1 = 0.0; c.alpha = 0.01; c.H_ext = {0, 0, 0};
    BatchedLLGGPU b(R, g, c, 1e-14, 778u);
    b.set_J(std::vector<double>(R, 0.0));
    b.set_T(std::vector<double>(R, 300.0));
    b.set_uniform(0.0, 1.0, 0.0);
    const size_t S = size_t(R) * N;
    std::vector<std::vector<double>> dx(kSteps, std::vector<double>(S)), dz = dx;
    auto prev = b.get_state();   // [r*3N + c*N + i]
    for (int k = 0; k < kSteps; ++k) {
        b.run(1);
        const auto cur = b.get_state();
        for (int r = 0; r < R; ++r)
            for (int i = 0; i < N; ++i) {
                const size_t base = size_t(r) * 3 * N;
                dx[k][size_t(r) * N + i] = cur[base + i]         - prev[base + i];
                dz[k][size_t(r) * N + i] = cur[base + 2 * N + i] - prev[base + 2 * N + i];
            }
        prev = cur;
    }
    const Stats st = analyse(dx, dz);
    INFO("max|corr|=" << st.max_corr << " max|corr(sq)|=" << st.max_sqcorr
         << " var_x/var_z=" << st.var_ratio);
    REQUIRE(st.max_corr < 0.05);
    REQUIRE(st.max_sqcorr < 0.035);   // stride 3 gives 0.059; floor ~0.004
    REQUIRE(std::abs(st.var_ratio - 1.0) < 0.05);
}

TEST_CASE("DepondtMertensGPU thermal noise: no cross-step x-z correlation", "[gpu][rng]") {
    const int nx = 256, ny = 256, N = nx * ny;
    StructuredGrid g(nx, ny, 1, 2e-9, 2e-9, 1e-9);
    Material mat;
    mat.Ms = 580e3; mat.alpha = 0.01; mat.A_exchange = 0.0; mat.K_uniaxial = 0.0;
    VectorField3D m(g);
    m.set_uniform({0.0, 1.0, 0.0});
    DepondtMertensGPU integ(g, 1e-14, 779u);
    integ.upload(m);
    ZeroDemagGPU zero;
    FieldSumGPU none;
    std::vector<std::vector<double>> dx(kSteps, std::vector<double>(N)), dz = dx;
    VectorField3D prev(g), cur(g);
    integ.download(prev);
    for (int k = 0; k < kSteps; ++k) {
        integ.step(mat, zero, none, 300.0);
        integ.download(cur);
        for (int i = 0; i < N; ++i) {
            dx[k][i] = cur[i].x - prev[i].x;
            dz[k][i] = cur[i].z - prev[i].z;
        }
        std::swap(prev, cur);
    }
    const Stats st = analyse(dx, dz);
    INFO("max|corr|=" << st.max_corr << " max|corr(sq)|=" << st.max_sqcorr
         << " var_x/var_z=" << st.var_ratio);
    REQUIRE(st.max_corr < 0.05);
    REQUIRE(st.max_sqcorr < 0.035);
    REQUIRE(std::abs(st.var_ratio - 1.0) < 0.05);
}
