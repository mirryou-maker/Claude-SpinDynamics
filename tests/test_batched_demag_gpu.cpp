// test_batched_demag_gpu.cpp — BatchedDemagGPU (uniform-grid engine) precision.
//
// The per-step convolution runs in GReal precision (D2Z/Z2D in the double
// build, R2C/C2R in the MICROMAG_FLOAT32 build); the Newell kernel is built and
// transformed in double and rounded to GReal once. Checks, in both builds:
//   (i)   R = 1 and R = 3 batched field == DemagFieldGPU per replica (same
//         build precision, same kernel construction)
//   (ii)  batched field == CPU DemagField (FFTW, double) — i.e. the f32 batched
//         path is within single-precision tolerance of the double result
//   (iii) replicas are independent: replica r of a batch == the R = 1 batch
//         of the same state (no cross-replica leakage through the batched FFT)
// on a thin film (rank-2 FFT, nz = 1) and a 3-D grid (rank-3 FFT, nz = 3).
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "gpu_test_tol.hpp"
#include "micromag/batched_demag_gpu.hpp"
#include "micromag/demag.hpp"
#include "micromag/demag_gpu.hpp"
#include "micromag/field.hpp"
#include "micromag/grid.hpp"
#include "micromag/material.hpp"

using namespace micromag;

namespace {

constexpr double kMs = 1.0e6;

Vec3 m_cell(const StructuredGrid& g, Index idx, int r) {
    const Index nxy = g.nx() * g.ny();
    const Index i = idx % g.nx(), j = (idx / g.nx()) % g.ny(), k = idx / nxy;
    const double th = 0.3 + 0.21 * i - 0.13 * j + 0.4 * k + 0.37 * r;
    const double ph = 0.9 * i + 0.25 * j - 0.6 * k + 1.3 * r;
    return Vec3{std::sin(th) * std::cos(ph), std::sin(th) * std::sin(ph), std::cos(th)};
}

std::vector<double> batch_state(const StructuredGrid& g, int R) {
    const Index N = g.size();
    std::vector<double> st(static_cast<size_t>(R) * 3 * N);
    for (int r = 0; r < R; ++r)
        for (Index i = 0; i < N; ++i) {
            const Vec3 v = m_cell(g, i, r);
            double* b = st.data() + static_cast<size_t>(r) * 3 * N;
            b[i] = v.x; b[N + i] = v.y; b[2 * N + i] = v.z;
        }
    return st;
}

// max |a - H_ref| over replica r, and max |H_ref|, accumulated into (d, h)
void cmp(const std::vector<double>& Hb, int r, const VectorField3D& H, Index N,
         double& d, double& h) {
    const double* p = Hb.data() + static_cast<size_t>(r) * 3 * N;
    for (Index i = 0; i < N; ++i) {
        d = std::max({d, std::abs(p[i] - H[i].x), std::abs(p[N + i] - H[i].y),
                      std::abs(p[2 * N + i] - H[i].z)});
        h = std::max({h, std::abs(H[i].x), std::abs(H[i].y), std::abs(H[i].z)});
    }
}

}  // namespace

TEST_CASE("BatchedDemagGPU uniform engine matches DemagFieldGPU and CPU DemagField",
          "[gpu][batched][demag]") {
    Material mat;
    mat.Ms = kMs;
    const StructuredGrid grids[] = {StructuredGrid(16, 16, 1, 5e-9, 5e-9, 1.5e-9),
                                    StructuredGrid(9, 7, 3, 3e-9, 4e-9, 2e-9)};
    for (const StructuredGrid& g : grids) {
        const Index N = g.size();
        for (int R : {1, 3}) {
            BatchedDemagGPU bd(g, R);
            REQUIRE_FALSE(bd.is_layered());
            const auto st = batch_state(g, R);
            const auto Hb = bd.field_host(st, kMs);

            DemagFieldGPU gpu1(g);
            DemagField cpu(g);
            double d_gpu = 0, h_gpu = 0, d_cpu = 0, h_cpu = 0;
            for (int r = 0; r < R; ++r) {
                VectorField3D m(g), Hg(g), Hc(g);
                Hg.set_uniform({0, 0, 0});
                Hc.set_uniform({0, 0, 0});
                const double* b = st.data() + static_cast<size_t>(r) * 3 * N;
                for (Index i = 0; i < N; ++i) m[i] = Vec3{b[i], b[N + i], b[2 * N + i]};
                gpu1.accumulate(m, mat, Hg);
                cpu.accumulate(m, mat, Hc);
                cmp(Hb, r, Hg, N, d_gpu, h_gpu);
                cmp(Hb, r, Hc, N, d_cpu, h_cpu);
            }
            const double rel_gpu = d_gpu / h_gpu, rel_cpu = d_cpu / h_cpu;
            std::printf("[batched][demag] %lldx%lldx%lld R=%d (GReal %zu B): "
                        "vs DemagFieldGPU %.2e, vs CPU double %.2e (max|dH|/max|H|)\n",
                        (long long)g.nx(), (long long)g.ny(), (long long)g.nz(), R,
                        sizeof(GReal), rel_gpu, rel_cpu);
            // double build: round-off of two FP64 FFT paths; float32 build:
            // single-precision FFT (eps_f32 ~ 6e-8 times a log(N) growth).
            CHECK(rel_gpu <= gtol(1e-12, 2e-5));
            CHECK(rel_cpu <= gtol(1e-12, 2e-5));
        }
    }
}

TEST_CASE("BatchedDemagGPU replicas are independent (batch == R=1 per replica)",
          "[gpu][batched][demag]") {
    const StructuredGrid g(12, 10, 2, 4e-9, 4e-9, 1.5e-9);
    const Index N = g.size();
    const int R = 5;
    const auto st = batch_state(g, R);
    BatchedDemagGPU bd(g, R);
    const auto Hb = bd.field_host(st, kMs);
    BatchedDemagGPU b1(g, 1);
    double dmax = 0;
    for (int r = 0; r < R; ++r) {
        const std::vector<double> one(st.begin() + static_cast<long>(r) * 3 * N,
                                      st.begin() + static_cast<long>(r + 1) * 3 * N);
        const auto H1 = b1.field_host(one, kMs);
        for (Index i = 0; i < 3 * N; ++i)
            dmax = std::max(dmax, std::abs(H1[i] - Hb[static_cast<size_t>(r) * 3 * N + i]));
    }
    std::printf("[batched][demag] replica independence: max|H_batch - H_R1| = %.2e A/m\n", dmax);
    // cuFFT may choose a different algorithm for batch 3R vs 3, so allow round-off.
    CHECK(dmax <= gtol(1e-6, 2.0));   // |H| ~ 1e6 A/m
}
