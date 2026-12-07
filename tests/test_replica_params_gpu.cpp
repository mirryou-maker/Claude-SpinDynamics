// test_replica_params_gpu.cpp — F2: per-replica material parameters for the
// replica-batched engines (BatchedMacrospinGPU, BatchedLLGGPU).
//
// (a) uniform per-replica arrays (= cfg values) are BITWISE the default run
//     (same seed, T > 0, J != 0), macrospin and grid (+demag, uniform/layered)
// (b) heterogeneous per-replica Ms, K1, alpha, easy axis, d_free (and V for the
//     macrospin) == each replica's separate R = 1 run with those values as cfg,
//     same seed and Philox subsequence offset (set_rng_offset), T > 0
// (c) heterogeneous Ms with demag: the Ms_r-scaled demag source path
// (d) argument validation
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "gpu_test_tol.hpp"
#include "micromag/batched_llg_gpu.hpp"
#include "micromag/batched_macrospin_gpu.hpp"
#include "micromag/grid.hpp"

using namespace micromag;

namespace {

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
    return d;
}

BatchedMacrospinConfig mcfg() {
    BatchedMacrospinConfig c;
    c.Ms = 1.1e6; c.alpha = 0.01; c.V = 40e-9 * 40e-9 * 1.5e-9;
    c.K1 = 8e5; c.easy = {0, 0, 1};
    c.H_ext = {2e3, 0, -5e3};
    c.d_free = 1.5e-9; c.P = 0.6; c.Lambda = 1.5; c.beta = 0.1;
    c.p = {0.05, 0, 1};
    return c;
}

BatchedLLGConfig lcfg() {
    BatchedLLGConfig c;
    c.Ms = 8e5; c.alpha = 0.05; c.A = 1.3e-11; c.K1 = 6e5; c.easy = {0, 0, 1};
    c.H_ext = {1e3, 0, 0};
    c.d_free = 2e-9; c.P = 0.5; c.Lambda = 1.2; c.beta = 0.05; c.p = {0, 0.1, 1};
    return c;
}

// per-replica parameter sets for the heterogeneous tests
struct Var {
    double Ms, K1, alpha, d, V, J, T;
    Vec3 easy;
};
const std::vector<Var> kVars = {
    {1.10e6, 8.0e5, 0.010, 1.5e-9, 2.4e-24, 1.0e11, 300.0, {0, 0, 1}},
    {0.95e6, 7.2e5, 0.020, 1.2e-9, 2.0e-24, 2.0e11, 350.0, {0.05, 0, 1}},
    {1.25e6, 9.1e5, 0.005, 1.9e-9, 3.1e-24, 3.0e11, 250.0, {0, -0.1, 1}},
    {1.00e6, 6.5e5, 0.030, 1.0e-9, 1.6e-24, 4.0e11, 400.0, {0.1, 0.1, 1}},
};

}  // namespace

// ---------------------------------------------------------------------------
TEST_CASE("F2 macrospin: uniform per-replica arrays are bitwise the default run",
          "[gpu][batched][replica_params]") {
    const int R = 64, nsteps = 3000;
    const auto cfg = mcfg();
    std::vector<double> J(R), T(R, 300.0);
    for (int r = 0; r < R; ++r) J[r] = 1e11 * (1 + r % 5);
    auto run = [&](bool set_uniform) {
        BatchedMacrospinGPU b(R, cfg, 1e-13, 77u);
        b.set_J(J); b.set_T(T);
        if (set_uniform) {
            b.set_Ms(std::vector<double>(R, cfg.Ms));
            b.set_K1(std::vector<double>(R, cfg.K1));
            b.set_alpha(std::vector<double>(R, cfg.alpha));
            b.set_d_free(std::vector<double>(R, cfg.d_free));
            b.set_V(std::vector<double>(R, cfg.V));
            std::vector<double> e(3 * R);
            for (int r = 0; r < R; ++r) { e[3*r] = cfg.easy.x; e[3*r+1] = cfg.easy.y; e[3*r+2] = cfg.easy.z; }
            b.set_easy_axis(e);
        }
        b.run(nsteps);
        return b.get_state();
    };
    const auto s0 = run(false), s1 = run(true);
    std::printf("[F2] macrospin uniform-array vs default: max|dm| = %.3e\n", max_abs_diff(s0, s1));
    CHECK(s0 == s1);
}

TEST_CASE("F2 macrospin: heterogeneous replicas == separate R=1 runs (T>0, same seed)",
          "[gpu][batched][replica_params]") {
    const int R = int(kVars.size()), nsteps = 4000;
    const unsigned seed = 2024u;
    const double dt = 1e-13;
    BatchedMacrospinGPU b(R, mcfg(), dt, seed);
    std::vector<double> Ms, K1, al, d, V, J, T, e;
    for (const auto& v : kVars) {
        Ms.push_back(v.Ms); K1.push_back(v.K1); al.push_back(v.alpha); d.push_back(v.d);
        V.push_back(v.V); J.push_back(v.J); T.push_back(v.T);
        e.push_back(v.easy.x); e.push_back(v.easy.y); e.push_back(v.easy.z);
    }
    b.set_Ms(Ms); b.set_K1(K1); b.set_alpha(al); b.set_d_free(d); b.set_V(V);
    b.set_easy_axis(e); b.set_J(J); b.set_T(T);
    // start every replica along +z (common start; easy axes are tilted)
    b.set_state(std::vector<double>{0,0,1, 0,0,1, 0,0,1, 0,0,1});
    b.run(nsteps);
    const auto sb = b.get_state();

    double dmax = 0;
    for (int r = 0; r < R; ++r) {
        auto c = mcfg();
        c.Ms = kVars[r].Ms; c.K1 = kVars[r].K1; c.alpha = kVars[r].alpha;
        c.d_free = kVars[r].d; c.V = kVars[r].V; c.easy = kVars[r].easy;
        BatchedMacrospinGPU s(1, c, dt, seed);
        s.set_rng_offset((unsigned long long)r);
        s.set_J({kVars[r].J}); s.set_T({kVars[r].T});
        s.set_state({0, 0, 1});
        s.run(nsteps);
        const auto ss = s.get_state();
        for (int k = 0; k < 3; ++k) dmax = std::max(dmax, std::abs(ss[k] - sb[3*r + k]));
    }
    std::printf("[F2] macrospin heterogeneous batch vs R=1 runs: max|dm| = %.3e\n", dmax);
    CHECK(dmax <= gtol(1e-12, 1e-5));
    // the replicas really differ (the test is not vacuous)
    CHECK(std::abs(sb[2] - sb[5]) + std::abs(sb[2] - sb[8]) > 1e-3);
}

TEST_CASE("F2 macrospin: refill restarts at the replica's own easy axis",
          "[gpu][batched][replica_params]") {
    BatchedMacrospinGPU b(2, mcfg(), 1e-13, 1u);
    b.set_easy_axis({1, 0, 0, 0, 0, 1});
    b.set_state({0, 1, 0, 0, 1, 0});
    b.refill({0, 1});
    const auto s = b.get_state();
    CHECK(s[0] == 1.0); CHECK(s[1] == 0.0); CHECK(s[2] == 0.0);
    CHECK(s[3] == 0.0); CHECK(s[4] == 0.0); CHECK(s[5] == 1.0);
}

// ---------------------------------------------------------------------------
namespace {

std::vector<double> tilted_state(const StructuredGrid& g, int R) {
    const int N = int(g.size());
    std::vector<double> m(size_t(R) * 3 * N);
    for (int r = 0; r < R; ++r)
        for (int i = 0; i < N; ++i) {
            const double a = 0.15 + 0.01 * ((i * 7 + r * 3) % 11);
            m[size_t(r)*3*N + 0*N + i] = std::sin(a) * std::cos(0.3 * i);
            m[size_t(r)*3*N + 1*N + i] = std::sin(a) * std::sin(0.3 * i);
            m[size_t(r)*3*N + 2*N + i] = std::cos(a);
        }
    return m;
}

void llg_uniform_bitwise(const StructuredGrid& g, bool demag) {
    const int R = 4, nsteps = 300;
    const auto cfg = lcfg();
    auto run = [&](bool set_uniform) {
        BatchedLLGGPU b(R, g, cfg, 2e-14, 9u);
        if (demag) b.enable_demag();
        b.set_J({1e11, 2e11, 3e11, 4e11});
        b.set_T({300, 300, 200, 100});
        if (set_uniform) {
            b.set_Ms(std::vector<double>(R, cfg.Ms));
            b.set_K1(std::vector<double>(R, cfg.K1));
            b.set_alpha(std::vector<double>(R, cfg.alpha));
            b.set_d_free(std::vector<double>(R, cfg.d_free));
            std::vector<double> e(3 * R);
            for (int r = 0; r < R; ++r) { e[3*r] = cfg.easy.x; e[3*r+1] = cfg.easy.y; e[3*r+2] = cfg.easy.z; }
            b.set_easy_axis(e);
        }
        b.set_state(tilted_state(g, R));
        b.run(nsteps);
        return b.get_state();
    };
    const auto s0 = run(false), s1 = run(true);
    std::printf("[F2] LLG uniform-array vs default (nz=%d, demag=%d): max|dm| = %.3e\n",
                int(g.nz()), int(demag), max_abs_diff(s0, s1));
    CHECK(s0 == s1);
}

void llg_heterogeneous(const StructuredGrid& g, bool demag, double tol64, double tol32) {
    const int R = 3, nsteps = 300;
    const int N = int(g.size());
    const unsigned seed = 31u;
    const double dt = 2e-14;
    const auto st = tilted_state(g, R);
    BatchedLLGGPU b(R, g, lcfg(), dt, seed);
    if (demag) b.enable_demag();
    std::vector<double> Ms, K1, al, d, J, T, e;
    for (int r = 0; r < R; ++r) {
        const auto& v = kVars[size_t(r)];
        Ms.push_back(v.Ms * 0.8); K1.push_back(v.K1); al.push_back(v.alpha * 3);
        d.push_back(v.d); J.push_back(v.J); T.push_back(v.T);
        e.push_back(v.easy.x); e.push_back(v.easy.y); e.push_back(v.easy.z);
    }
    b.set_Ms(Ms); b.set_K1(K1); b.set_alpha(al); b.set_d_free(d); b.set_easy_axis(e);
    b.set_J(J); b.set_T(T);
    b.set_state(st);
    b.run(nsteps);
    const auto sb = b.get_state();

    double dmax = 0, spread = 0;
    for (int r = 0; r < R; ++r) {
        auto c = lcfg();
        const auto& v = kVars[size_t(r)];
        c.Ms = v.Ms * 0.8; c.K1 = v.K1; c.alpha = v.alpha * 3; c.d_free = v.d; c.easy = v.easy;
        BatchedLLGGPU s(1, g, c, dt, seed);
        if (demag) s.enable_demag();
        s.set_rng_offset((unsigned long long)r * (unsigned long long)N);
        s.set_J({v.J}); s.set_T({v.T});
        s.set_state(std::vector<double>(st.begin() + size_t(r)*3*N, st.begin() + size_t(r+1)*3*N));
        s.run(nsteps);
        const auto ss = s.get_state();
        for (int i = 0; i < 3 * N; ++i) {
            dmax = std::max(dmax, std::abs(ss[size_t(i)] - sb[size_t(r)*3*N + size_t(i)]));
            if (r > 0) spread = std::max(spread, std::abs(sb[size_t(i)] - sb[size_t(r)*3*N + size_t(i)]));
        }
    }
    std::printf("[F2] LLG heterogeneous batch vs R=1 runs (nz=%d, demag=%d): max|dm| = %.3e "
                "(replica spread %.3e)\n", int(g.nz()), int(demag), dmax, spread);
    CHECK(dmax <= gtol(tol64, tol32));
    CHECK(spread > 1e-3);
}

}  // namespace

TEST_CASE("F2 LLG: uniform per-replica arrays are bitwise the default run",
          "[gpu][batched][replica_params]") {
    llg_uniform_bitwise(StructuredGrid(8, 8, 1, 2e-9, 2e-9, 1.5e-9), false);
    llg_uniform_bitwise(StructuredGrid(8, 8, 1, 2e-9, 2e-9, 1.5e-9), true);
    llg_uniform_bitwise(StructuredGrid(6, 5, 2e-9, 2e-9, {0.8e-9, 1.5e-9, 1e-9}), true);
}

TEST_CASE("F2 LLG: heterogeneous replicas == separate R=1 runs (T>0, same seed)",
          "[gpu][batched][replica_params]") {
    // no demag: identical arithmetic per replica → round-off level
    llg_heterogeneous(StructuredGrid(8, 8, 1, 2e-9, 2e-9, 1.5e-9), false, 1e-12, 1e-5);
    // demag (heterogeneous Ms → Ms_r-scaled source; cuFFT batch 3R vs 3)
    llg_heterogeneous(StructuredGrid(8, 8, 1, 2e-9, 2e-9, 1.5e-9), true, 1e-10, 1e-4);
    // layered grid + layered batched demag
    llg_heterogeneous(StructuredGrid(6, 5, 2e-9, 2e-9, {0.8e-9, 1.5e-9, 1e-9}), true, 1e-10, 1e-4);
}

TEST_CASE("F2: per-replica setters validate their arguments", "[gpu][batched][replica_params]") {
    BatchedMacrospinGPU b(3, mcfg(), 1e-13, 1u);
    CHECK_THROWS_AS(b.set_Ms({1e6, 1e6}), std::invalid_argument);
    CHECK_THROWS_AS(b.set_Ms({1e6, 0.0, 1e6}), std::invalid_argument);
    CHECK_THROWS_AS(b.set_alpha({0.1, -0.1, 0.1}), std::invalid_argument);
    CHECK_THROWS_AS(b.set_d_free({1e-9, 1e-9, -1e-9}), std::invalid_argument);
    CHECK_THROWS_AS(b.set_V({1e-24, 0.0, 1e-24}), std::invalid_argument);
    CHECK_THROWS_AS(b.set_easy_axis({0, 0, 1, 0, 0, 0, 1, 0, 0}), std::invalid_argument);
    CHECK_THROWS_AS(b.set_easy_axis({0, 0, 1}), std::invalid_argument);
    BatchedLLGGPU l(2, StructuredGrid(4, 4, 1, 2e-9, 2e-9, 1e-9), lcfg(), 1e-14, 1u);
    CHECK_THROWS_AS(l.set_K1({1e5}), std::invalid_argument);
    CHECK_THROWS_AS(l.set_Ms({1e6, -1.0}), std::invalid_argument);
    CHECK_THROWS_AS(l.set_easy_axis({0, 0, 0, 0, 0, 1}), std::invalid_argument);
}
