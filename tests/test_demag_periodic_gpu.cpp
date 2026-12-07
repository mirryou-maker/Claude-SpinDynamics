// test_demag_periodic_gpu.cpp — DemagFieldPeriodicGPU accuracy tests
// Verifies GPU periodic demag matches CPU DemagFieldPeriodic within
// floating-point tolerance and validates k=0 zeroing (uniform m -> H=0).
//
// Tag: [demag_periodic][gpu]
// Build: cmake --preset windows-msvc-cuda

#ifdef MICROMAG_CUDA

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <cstdlib>

#include "gpu_test_tol.hpp"
#include "micromag/grid.hpp"
#include "micromag/field.hpp"
#include "micromag/material.hpp"
#include "micromag/demag_periodic.hpp"
#include "micromag/demag_periodic_gpu.hpp"
#include "micromag/effective_field_gpu_iface.hpp"
#include "micromag/rk4_integrator_gpu.hpp"
#include "micromag/effective_field.hpp"
#include "micromag/integrator.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <memory>
#include <vector>

using namespace micromag;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

// ---------------------------------------------------------------------------
// Helper: compute H_demag for both CPU and GPU, return pair
// ---------------------------------------------------------------------------
static std::pair<VectorField3D, VectorField3D>
demag_per_both(const StructuredGrid& g, const Material& mat, const Vec3& m_dir,
               int n_rep = 2)
{
    VectorField3D m(g); m.set_uniform(m_dir);
    VectorField3D Hc(g), Hg(g);
    for (Index i = 0; i < g.size(); ++i) Hc[i] = Hg[i] = {0, 0, 0};

    DemagFieldPeriodic    cpu(g, n_rep); cpu.accumulate(m, mat, Hc);
    DemagFieldPeriodicGPU gpu(g, n_rep); gpu.accumulate(m, mat, Hg);
    return {Hc, Hg};
}

static double max_abs(const VectorField3D& a, const VectorField3D& b) {
    double mx = 0;
    for (Index i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::abs(a[i].x - b[i].x));
        mx = std::max(mx, std::abs(a[i].y - b[i].y));
        mx = std::max(mx, std::abs(a[i].z - b[i].z));
    }
    return mx;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST_CASE("DemagFieldPeriodicGPU: uniform m gives H=0 (k=0 zeroed)", "[demag_periodic][gpu]") {
    // Periodic BC: uniform magnetisation has no demag field (shape-independent)
    StructuredGrid g(8, 8, 4, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();

    DemagFieldPeriodicGPU demag(g, 2);
    VectorField3D m(g); m.set_uniform(Vec3{1, 0, 0});
    VectorField3D H(g);
    for (Index i = 0; i < H.size(); ++i) H[i] = {0, 0, 0};
    demag.accumulate(m, mat, H);

    // All H components should be < 1 A/m (numerical noise level)
    double Hmax = 0;
    for (Index i = 0; i < H.size(); ++i)
        Hmax = std::max({Hmax, std::abs(H[i].x), std::abs(H[i].y), std::abs(H[i].z)});
    REQUIRE_THAT(Hmax, WithinAbs(0.0, 1.0));  // < 1 A/m noise
}

TEST_CASE("DemagFieldPeriodicGPU: matches CPU for Mx excitation (8x8x4)", "[demag_periodic][gpu]") {
    StructuredGrid g(8, 8, 4, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();

    auto [Hc, Hg] = demag_per_both(g, mat, Vec3{1, 0, 0});
    // Shared image-sum kernel (demag_tensor.hpp) → double build agrees to
    // round-off; f32 keeps the historic single-precision tolerance.
    REQUIRE_THAT(max_abs(Hc, Hg), WithinAbs(0.0, gtol(1e-5, 1e4)));
}

TEST_CASE("DemagFieldPeriodicGPU: matches CPU for Mz excitation (8x8x4)", "[demag_periodic][gpu]") {
    StructuredGrid g(8, 8, 4, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();

    auto [Hc, Hg] = demag_per_both(g, mat, Vec3{0, 0, 1});
    REQUIRE_THAT(max_abs(Hc, Hg), WithinAbs(0.0, gtol(1e-5, 1e4)));
}

TEST_CASE("DemagFieldPeriodicGPU: matches CPU for random m (16x12x2)", "[demag_periodic][gpu]") {
    StructuredGrid g(16, 12, 2, 4e-9, 4e-9, 4e-9);
    Material mat = Material::permalloy();

    VectorField3D m(g);
    // Use a deterministic non-uniform m (sine-wave pattern)
    const Index N = g.nx(), ny = g.ny(), nz = g.nz();
    for (Index iz = 0; iz < nz; ++iz)
    for (Index iy = 0; iy < ny; ++iy)
    for (Index ix = 0; ix < N;  ++ix) {
        const double theta = 2*3.14159*ix/N;
        m[g.linear_index(ix,iy,iz)] = Vec3{std::cos(theta), std::sin(theta), 0};
    }

    VectorField3D Hc(g), Hg(g);
    for (Index i = 0; i < g.size(); ++i) Hc[i] = Hg[i] = {0, 0, 0};
    DemagFieldPeriodic    cpu(g); cpu.accumulate(m, mat, Hc);
    DemagFieldPeriodicGPU gpu(g); gpu.accumulate(m, mat, Hg);

    // Before 2026-12 this needed 5e4 A/m: the GPU class had its own Newell
    // helper that dropped the x<0 / y<0 atan terms of g(x,y,z) (wrong N_xy,
    // N_xz, N_yz at negative minimum-image offsets). Now one shared kernel.
    REQUIRE_THAT(max_abs(Hc, Hg), WithinAbs(0.0, gtol(1e-5, 5e4)));
}

TEST_CASE("DemagFieldPeriodicGPU: energy matches CPU", "[demag_periodic][gpu]") {
    StructuredGrid g(8, 8, 2, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();

    VectorField3D m(g);
    const Index nx = g.nx(), ny = g.ny(), nz = g.nz();
    for (Index iz=0; iz<nz; ++iz)
    for (Index iy=0; iy<ny; ++iy)
    for (Index ix=0; ix<nx; ++ix) {
        double phi = 2*3.14159*ix/nx + 3.14159*iy/ny;
        m[g.linear_index(ix,iy,iz)] = Vec3{std::cos(phi), std::sin(phi), 0};
    }

    DemagFieldPeriodic    cpu(g);
    DemagFieldPeriodicGPU gpu(g);
    const Real E_cpu = cpu.energy(m, mat);
    const Real E_gpu = gpu.energy(m, mat);

    // Use absolute tolerance: energy magnitudes can be very small
    const Real E_ref = std::max(std::abs(E_cpu), std::abs(E_gpu));
    REQUIRE_THAT(std::abs(E_gpu - E_cpu), WithinAbs(0.0, gtol(1e-11, 1e-4) * E_ref + 1e-30));
}

TEST_CASE("DemagFieldPeriodicGPU: accumulate is additive (H_out += H_demag)", "[demag_periodic][gpu]") {
    // accumulate() adds to existing H_out, not overwrite
    StructuredGrid g(4, 4, 2, 5e-9, 5e-9, 5e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g); m.set_uniform(Vec3{0, 1, 0});

    DemagFieldPeriodicGPU demag(g);

    VectorField3D H1(g), H2(g);
    for (Index i=0; i<g.size(); ++i) H1[i] = H2[i] = {1e5, 0, 0};  // pre-filled

    demag.accumulate(m, mat, H1);  // should ADD to pre-filled

    // Compare: H1 should equal H2 + H_demag
    VectorField3D Hd(g);
    for (Index i=0; i<g.size(); ++i) Hd[i] = {0, 0, 0};
    demag.accumulate(m, mat, Hd);

    for (Index i=0; i<g.size(); ++i) {
        REQUIRE_THAT(H1[i].x, WithinAbs(H2[i].x + Hd[i].x, 1.0));
        REQUIRE_THAT(H1[i].y, WithinAbs(H2[i].y + Hd[i].y, 1.0));
        REQUIRE_THAT(H1[i].z, WithinAbs(H2[i].z + Hd[i].z, 1.0));
    }
}

// ---------------------------------------------------------------------------
// v1.1.1 regression: the device-pointer path (used by every GPU integrator,
// RelaxGPU, MinimizeGPU and FieldSumGPU) receives the UNIT vector m and must
// apply Ms itself. v1.0.0-v1.1.0 omitted Ms there, so H_demag was 1/Ms too
// small in GPU time integration. The host accumulate() tests above never
// exercised this path, and uniform m (H = 0 under PBC) hides it entirely.
// ---------------------------------------------------------------------------
static void fill_nonuniform(const StructuredGrid& g, VectorField3D& m) {
    for (Index iz = 0; iz < g.nz(); ++iz)
    for (Index iy = 0; iy < g.ny(); ++iy)
    for (Index ix = 0; ix < g.nx(); ++ix) {
        const double a = 2*3.141592653589793*ix/g.nx() + 0.7*iy + 0.3*iz;
        const double b = 0.4*std::sin(1.3*ix + 0.5*iz) + 0.2*iy;
        Vec3 v{std::cos(a)*std::cos(b), std::sin(a)*std::cos(b), std::sin(b)};
        m[g.linear_index(ix,iy,iz)] = v * (1.0/v.norm());
    }
}

TEST_CASE("DemagFieldPeriodicGPU: device-pointer path matches CPU (non-uniform 3D m)",
          "[demag_periodic][gpu]") {
    StructuredGrid g(16, 12, 4, 4e-9, 5e-9, 3e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g); fill_nonuniform(g, m);

    VectorField3D Hc(g);
    for (Index i = 0; i < g.size(); ++i) Hc[i] = {0, 0, 0};
    DemagFieldPeriodic cpu(g); cpu.accumulate(m, mat, Hc);

    const size_t N = static_cast<size_t>(g.size());
    std::vector<GReal> h_m(3*N), h_H(3*N, GReal(0));
    for (size_t i = 0; i < N; ++i) {
        const Vec3& v = m[static_cast<Index>(i)];
        h_m[i] = static_cast<GReal>(v.x); h_m[i+N] = static_cast<GReal>(v.y);
        h_m[i+2*N] = static_cast<GReal>(v.z);
    }
    GReal *d_m = nullptr, *d_H = nullptr;
    REQUIRE(cudaMalloc(&d_m, 3*N*sizeof(GReal)) == cudaSuccess);
    REQUIRE(cudaMalloc(&d_H, 3*N*sizeof(GReal)) == cudaSuccess);
    cudaMemcpy(d_m, h_m.data(), 3*N*sizeof(GReal), cudaMemcpyHostToDevice);
    cudaMemset(d_H, 0, 3*N*sizeof(GReal));

    DemagFieldPeriodicGPU gpu(g);
    gpu.accumulate_gpu_ptr(d_m, mat, d_H);
    cudaDeviceSynchronize();
    cudaMemcpy(h_H.data(), d_H, 3*N*sizeof(GReal), cudaMemcpyDeviceToHost);
    cudaFree(d_m); cudaFree(d_H);

    double hmax = 0, err = 0;
    for (size_t i = 0; i < N; ++i) {
        const Vec3& c = Hc[static_cast<Index>(i)];
        hmax = std::max({hmax, std::abs(c.x), std::abs(c.y), std::abs(c.z)});
        err  = std::max({err, std::abs(c.x - h_H[i]), std::abs(c.y - h_H[i+N]),
                         std::abs(c.z - h_H[i+2*N])});
    }
    REQUIRE(hmax > 1e4);                       // the field is not trivially zero
    REQUIRE(err <= gtol(1e-9, 2e-4) * mat.Ms);  // round-off (f64) / f32 FFT level
}

TEST_CASE("DemagFieldPeriodicGPU: GPU RK4 trajectory matches CPU RK4 (demag only)",
          "[demag_periodic][gpu]") {
    StructuredGrid g(16, 16, 2, 4e-9, 4e-9, 4e-9);
    Material mat = Material::permalloy();
    VectorField3D m0(g); fill_nonuniform(g, m0);
    const double dt = 1e-14; const int nstep = 50;

    // CPU reference
    VectorField3D mc = m0;
    EffectiveFieldSum heff;
    heff.add(std::make_shared<DemagFieldPeriodic>(g));
    RK4Integrator cpu(dt);
    for (int k = 0; k < nstep; ++k) cpu.step(mc, mat, heff);

    // GPU: periodic demag through the device-pointer path, no extra fields
    // The integrator hands its stream to the demag (set_stream); declare it
    // first so it is destroyed last and the demag's cudaFreeAsync calls in
    // its destructor still see a live stream (otherwise a sticky
    // "invalid resource handle" leaks into the next test case).
    RK4IntegratorGPU gpu(g, dt);
    DemagFieldPeriodicGPU demag(g);
    FieldSumGPU none;
    gpu.upload(m0);
    for (int k = 0; k < nstep; ++k) gpu.step(mat, demag, none);
    VectorField3D mg(g); gpu.download(mg);

    double dm_cpu = 0, diff = 0;
    for (Index i = 0; i < g.size(); ++i) {
        dm_cpu = std::max(dm_cpu, (mc[i] - m0[i]).norm());
        diff   = std::max(diff,   (mc[i] - mg[i]).norm());
    }
    REQUIRE(dm_cpu > 1e-3);                     // demag actually moved m
    REQUIRE(diff <= gtol(1e-10, 1e-4));         // v1.1.0: diff ~ dm_cpu
}

#endif // MICROMAG_CUDA
