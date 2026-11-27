// Regression: replica-batched Slonczewski-STT paths vs the CPU reference.
//
// The batched kernels (BatchedMacrospinGPU, BatchedLLGGPU) carry their own STT
// implementation (Depondt rotation step), separate from SlonczewskiSTT. These
// tests pin them to the CPU RK4 + SlonczewskiSTT path at T = 0, for both the
// Gilbert-form (default) and legacy torque conventions, with alpha != 0,
// beta != 0 and Lambda != 1 so that every term of the torque is exercised.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "gpu_test_tol.hpp"
#include "micromag/anisotropy.hpp"
#include "micromag/batched_llg_gpu.hpp"
#include "micromag/batched_macrospin_gpu.hpp"
#include "micromag/effective_field.hpp"
#include "micromag/exchange.hpp"
#include "micromag/field.hpp"
#include "micromag/grid.hpp"
#include "micromag/integrator.hpp"
#include "micromag/material.hpp"
#include "micromag/spin_torque.hpp"
#include "micromag/zeeman.hpp"

using namespace micromag;

namespace {

constexpr Real kMs = 1.0e6, kK = 0.8e6, kAlpha = 0.1, kBeta = 0.3, kLambda = 2.0;
constexpr Real kP = 0.6, kD = 1.5e-9, kDt = 1e-14;
const Vec3 kP_hat{0.3, 0.0, 1.0};            // tilted polariser (normalised below)
const Vec3 kH{2e3, -1e3, 5e3};               // Zeeman field [A/m]

Material material() {
    Material mat;
    mat.Ms = kMs; mat.K_uniaxial = kK; mat.alpha = kAlpha;
    mat.A_exchange = 1.5e-11; mat.easy_axis = Vec3{0, 0, 1};
    return mat;
}

// CPU reference: RK4 with uniaxial + Zeeman (+ exchange) + SlonczewskiSTT, run
// at dt_ref = kDt/4 so its own error is negligible next to the batched
// (second-order Depondt) error.
void cpu_run(VectorField3D& m, Real J, bool gilbert, bool with_exchange, Real t_end) {
    const Material mat = material();
    EffectiveFieldSum heff;
    heff.add(std::make_shared<UniaxialAnisotropyField>());
    heff.add(std::make_shared<ZeemanField>(kH));
    if (with_exchange) heff.add(std::make_shared<ExchangeField>());
    SpinTorqueSum stt;
    auto s = std::make_shared<SlonczewskiSTT>(J, kP, kD, kP_hat / kP_hat.norm(), kBeta, kLambda);
    s->set_gilbert_form(gilbert);
    stt.add(s);
    const Real dt_ref = kDt / 4;
    RK4Integrator rk(dt_ref);
    const int n = static_cast<int>(std::lround(t_end / dt_ref));
    for (int k = 0; k < n; ++k) rk.step(m, mat, heff, &stt);
}

// The batched kernels use a second-order rotation scheme, the CPU reference a
// fourth-order one. Agreement is therefore checked as convergence: the batched
// error must be small and must fall by > 3x when dt is halved (4x expected).
// A wrong torque term would give a dt-independent difference.
void require_convergent(double d1, double d2, double f64_tol, double f32_tol) {
    INFO("max|dm| at dt = " << d1 << ", at dt/2 = " << d2);
    REQUIRE(d1 <= gtol(f64_tol, f32_tol));
#ifndef MICROMAG_FLOAT32
    REQUIRE(d2 < d1 / 3.0);
#endif
}


Vec3 m0_cell(int i) {
    const Real th = 0.4 + 0.05 * i, ph = 0.3 * i;
    return Vec3{std::sin(th) * std::cos(ph), std::sin(th) * std::sin(ph), std::cos(th)};
}

}  // namespace

TEST_CASE("BatchedMacrospinGPU STT converges to CPU RK4 + SlonczewskiSTT (T=0)", "[gpu][batched][stt]") {
    const std::vector<double> Js = {-4e11, 7e11};
    const int R = static_cast<int>(Js.size());
    const Real t_end = 50e-12;
    for (bool gilbert : {true, false}) {
        auto run_batched = [&](Real dt) {
            BatchedMacrospinConfig c;
            c.Ms = kMs; c.alpha = kAlpha; c.K1 = kK; c.easy = Vec3{0, 0, 1}; c.H_ext = kH;
            c.d_free = kD; c.P = kP; c.Lambda = kLambda; c.beta = kBeta;
            c.gilbert_form = gilbert; c.p = kP_hat; c.V = 1e-24;
            BatchedMacrospinGPU b(R, c, dt, 7u);
            b.set_J(Js);
            b.set_T(std::vector<double>(R, 0.0));
            std::vector<double> st;
            for (int r = 0; r < R; ++r) { const Vec3 v = m0_cell(r); st.insert(st.end(), {v.x, v.y, v.z}); }
            b.set_state(st);
            b.run(static_cast<int>(std::lround(t_end / dt)));
            return b.get_state();
        };
        const auto g1 = run_batched(kDt), g2 = run_batched(kDt / 2);
        for (int r = 0; r < R; ++r) {
            StructuredGrid g(1, 1, 1, 2e-9, 2e-9, kD);
            VectorField3D m(g);
            m.set_uniform(m0_cell(r));
            cpu_run(m, Real(Js[r]), gilbert, false, t_end);
            const Vec3 ref = m.at(0, 0, 0);
            auto dev = [&](const std::vector<double>& got) {
                return std::max({std::abs(got[3 * r] - ref.x), std::abs(got[3 * r + 1] - ref.y),
                                 std::abs(got[3 * r + 2] - ref.z)});
            };
            INFO("gilbert=" << gilbert << " r=" << r);
            require_convergent(dev(g1), dev(g2), 1e-6, 2e-4);
        }
    }
}

TEST_CASE("BatchedLLGGPU (R=2, no demag) STT converges to CPU RK4 per replica (T=0)", "[gpu][batched][stt]") {
    const int nx = 4, ny = 3, N = nx * ny;
    const Real t_end = 30e-12;
    StructuredGrid g(nx, ny, 1, 2e-9, 2e-9, kD);
    const std::vector<double> Js = {5e11, -3e11};
    const int R = static_cast<int>(Js.size());
    for (bool gilbert : {true, false}) {
        auto run_batched = [&](Real dt) {
            BatchedLLGConfig c;
            c.Ms = kMs; c.alpha = kAlpha; c.A = 1.5e-11; c.K1 = kK; c.easy = Vec3{0, 0, 1};
            c.H_ext = kH; c.d_free = kD; c.P = kP; c.Lambda = kLambda; c.beta = kBeta;
            c.gilbert_form = gilbert; c.p = kP_hat;
            BatchedLLGGPU b(R, g, c, dt, 11u);
            b.set_J(Js);
            b.set_T(std::vector<double>(R, 0.0));
            // replica-outermost, component-major: m[r*3N + comp*N + idx]
            std::vector<double> st(static_cast<size_t>(R) * 3 * N);
            for (int r = 0; r < R; ++r)
                for (int i = 0; i < N; ++i) {
                    const Vec3 v = m0_cell(i + r);
                    st[r * 3 * N + 0 * N + i] = v.x;
                    st[r * 3 * N + 1 * N + i] = v.y;
                    st[r * 3 * N + 2 * N + i] = v.z;
                }
            b.set_state(st);
            b.run(static_cast<int>(std::lround(t_end / dt)));
            return b.get_state();
        };
        const auto g1 = run_batched(kDt), g2 = run_batched(kDt / 2);
        for (int r = 0; r < R; ++r) {
            VectorField3D m(g);
            for (int i = 0; i < N; ++i) m.at(i % nx, i / nx, 0) = m0_cell(i + r);
            cpu_run(m, Real(Js[r]), gilbert, true, t_end);
            auto dev = [&](const std::vector<double>& got) {
                double d = 0;
                for (int i = 0; i < N; ++i) {
                    const Vec3 ref = m.at(i % nx, i / nx, 0);
                    d = std::max({d, std::abs(got[r * 3 * N + 0 * N + i] - ref.x),
                                  std::abs(got[r * 3 * N + 1 * N + i] - ref.y),
                                  std::abs(got[r * 3 * N + 2 * N + i] - ref.z)});
                }
                return d;
            };
            INFO("gilbert=" << gilbert << " r=" << r);
            require_convergent(dev(g1), dev(g2), 1e-4, 1e-3);
        }
    }
}

// R = 1 regression: BatchedLLGGPU vs the single-trajectory DepondtMertensGPU
// (same rotation scheme) at T = 0, J = 0, with and without demagnetization.
// Both use the same algorithm, so agreement is to round-off.
#include "micromag/demag_gpu.hpp"
#include "micromag/demag_gpu_iface.hpp"
#include "micromag/depondt_integrator_gpu.hpp"
#include "micromag/exchange_gpu.hpp"
#include "micromag/field_kernels_gpu.hpp"

TEST_CASE("BatchedLLGGPU R=1 reproduces DepondtMertensGPU (T=0)", "[gpu][batched]") {
    const int nx = 8, ny = 6, N = nx * ny, nsteps = 2000;
    StructuredGrid g(nx, ny, 1, 2e-9, 2e-9, 1.5e-9);
    Material mat = material();
    for (bool with_demag : {false, true}) {
        VectorField3D m0(g);
        for (int i = 0; i < N; ++i) m0.at(i % nx, i / nx, 0) = m0_cell(i);

        ExchangeFieldGPU exch(g);
        UniaxialAnisotropyFieldGPU ani(g);
        ZeemanFieldGPU zee(g, kH);
        FieldSumGPU fields; fields.add(exch); fields.add(ani); fields.add(zee);
        ZeroDemagGPU zero;
        DemagFieldGPU demag(g);
        DepondtMertensGPU ref(g, kDt);
        ref.upload(m0);
        for (int k = 0; k < nsteps; ++k)
            ref.step(mat, with_demag ? static_cast<IDemagGPU&>(demag) : zero, fields, 0.0);
        VectorField3D mr(g);
        ref.download(mr);

        BatchedLLGConfig c;
        c.Ms = kMs; c.alpha = kAlpha; c.A = mat.A_exchange; c.K1 = kK;
        c.easy = Vec3{0, 0, 1}; c.H_ext = kH;
        BatchedLLGGPU b(1, g, c, kDt, 3u);
        if (with_demag) b.enable_demag();
        b.set_J({0.0});
        b.set_T({0.0});
        std::vector<double> st(3 * N);
        for (int i = 0; i < N; ++i) {
            const Vec3 v = m0_cell(i);
            st[i] = v.x; st[N + i] = v.y; st[2 * N + i] = v.z;
        }
        b.set_state(st);
        b.run(nsteps);
        const auto got = b.get_state();
        double d = 0;
        for (int i = 0; i < N; ++i) {
            const Vec3 r = mr.at(i % nx, i / nx, 0);
            d = std::max({d, std::abs(got[i] - r.x), std::abs(got[N + i] - r.y),
                          std::abs(got[2 * N + i] - r.z)});
        }
        INFO("demag=" << with_demag << " max|dm|=" << d);
        // f32: the two demag paths sum in different orders; round-off grows to
        // ~6e-4 over 2000 steps (f64 agrees to ~1e-11).
        REQUIRE(d <= (with_demag ? gtol(1e-9, 2e-3) : gtol(1e-12, 1e-4)));
    }
}
