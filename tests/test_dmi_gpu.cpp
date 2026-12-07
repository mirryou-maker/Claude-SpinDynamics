// test_dmi_gpu.cpp — BulkDMIFieldGPU + InterfacialDMIFieldGPU accuracy tests.
// Compares GPU output against CPU BulkDMIField / InterfacialDMIField.
// Tag: [dmi][gpu]

#ifdef MICROMAG_CUDA

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>

#include "micromag/dmi.hpp"
#include "micromag/dmi_gpu.hpp"
#include "micromag/material_field.hpp"
#include "micromag/field.hpp"
#include "micromag/grid.hpp"
#include "micromag/material.hpp"
#include "gpu_test_tol.hpp"

using namespace micromag;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

static Material mat_py() {
    Material m = Material::permalloy();
    m.K_uniaxial = 0.0;
    return m;
}

// Max component-wise relative error, floor at tol_abs
static double max_rel_diff(const VectorField3D& ref, const VectorField3D& got,
                             double tol_abs = 1.0) {
    double mx = 0.0;
    for (Index i = 0; i < ref.size(); ++i)
    for (int c = 0; c < 3; ++c) {
        const double rv = (&ref[i].x)[c];
        const double gv = (&got[i].x)[c];
        mx = std::max(mx, std::abs(rv - gv) / std::max(std::abs(rv), tol_abs));
    }
    return mx;
}

// ---------------------------------------------------------------------------
// Bulk DMI
// ---------------------------------------------------------------------------

TEST_CASE("BulkDMIFieldGPU: uniform m -> zero field", "[dmi][gpu]") {
    StructuredGrid g(8, 8, 4, 5e-9, 5e-9, 5e-9);
    auto mat = mat_py();
    const Real D = 1e-3;
    VectorField3D m(g); m.set_uniform({0, 0, 1});
    VectorField3D H(g); for (Index i=0; i<H.size(); ++i) H[i]={0,0,0};

    BulkDMIFieldGPU gpu(g, D);
    gpu.accumulate(m, mat, H);

    // Interior: zero. Boundary cells carry the free-boundary DMI condition
    // field (mumax3-equivalent; the old zero-everywhere expectation WAS the
    // spurious-equilibrium bug). Interior cell of an 8x8x4 grid: (4,4,2).
    REQUIRE(H[g.linear_index(4, 4, 2)].norm() < 1.0);
    Real edge_sum = 0;
    for (Index i = 0; i < H.size(); ++i) edge_sum += H[i].norm();
    REQUIRE(edge_sum > 1e3);

    // Legacy OpenBC mode restores the pre-fix zero field.
    VectorField3D H2(g); for (Index i=0; i<H2.size(); ++i) H2[i]={0,0,0};
    BulkDMIFieldGPU gpu_open(g, D);
    gpu_open.set_open_bc(true);
    gpu_open.accumulate(m, mat, H2);
    for (Index i = 0; i < H2.size(); ++i)
        REQUIRE(H2[i].norm() < 1.0);
}

TEST_CASE("BulkDMIFieldGPU: matches CPU (spiral along x)", "[dmi][gpu]") {
    StructuredGrid g(12, 6, 4, 5e-9, 5e-9, 5e-9);
    auto mat = mat_py();
    const Real D = 2e-3;

    VectorField3D m(g);
    for (Index iz=0; iz<g.nz(); ++iz)
    for (Index iy=0; iy<g.ny(); ++iy)
    for (Index ix=0; ix<g.nx(); ++ix) {
        double phi = ix * 0.25;
        m.at(ix,iy,iz) = {std::cos(phi), std::sin(phi), 0};
    }

    VectorField3D Hc(g), Hg(g);
    for (Index i=0; i<g.size(); ++i) Hc[i]=Hg[i]={0,0,0};

    BulkDMIField    cpu(D);
    BulkDMIFieldGPU gpu(g, D);
    cpu.accumulate(m, mat, Hc);
    gpu.accumulate(m, mat, Hg);

    const double tol = mat.Ms * 1e-4;
    REQUIRE_THAT(max_rel_diff(Hc, Hg, tol), WithinAbs(0.0, 1e-6));
}

TEST_CASE("BulkDMIFieldGPU: matches CPU (3-D vortex)", "[dmi][gpu]") {
    StructuredGrid g(8, 8, 6, 5e-9, 5e-9, 4e-9);
    auto mat = mat_py();
    const Real D = 1.5e-3;

    VectorField3D m(g);
    for (Index iz=0; iz<g.nz(); ++iz)
    for (Index iy=0; iy<g.ny(); ++iy)
    for (Index ix=0; ix<g.nx(); ++ix) {
        double phi_x = ix * 0.2, phi_z = iz * 0.15;
        m.at(ix,iy,iz) = {std::cos(phi_x), std::sin(phi_z), std::sin(phi_x)*std::cos(phi_z)};
        m.at(ix,iy,iz) = m.at(ix,iy,iz) / m.at(ix,iy,iz).norm();
    }

    VectorField3D Hc(g), Hg(g);
    for (Index i=0; i<g.size(); ++i) Hc[i]=Hg[i]={0,0,0};

    BulkDMIField    cpu(D);
    BulkDMIFieldGPU gpu(g, D);
    cpu.accumulate(m, mat, Hc);
    gpu.accumulate(m, mat, Hg);

    REQUIRE_THAT(max_rel_diff(Hc, Hg, mat.Ms*1e-4), WithinAbs(0.0, micromag::gtol(1e-6, 5e-2)));
}

TEST_CASE("BulkDMIFieldGPU: D=0 -> no accumulation", "[dmi][gpu]") {
    StructuredGrid g(4, 4, 2, 5e-9, 5e-9, 5e-9);
    auto mat = mat_py();
    VectorField3D m(g); m.set_uniform({1,0,0});
    VectorField3D H(g); for (Index i=0; i<H.size(); ++i) H[i]={1e6,2e6,3e6};

    VectorField3D H_ref(g);
    for (Index i=0; i<H_ref.size(); ++i) H_ref[i]={1e6,2e6,3e6};

    BulkDMIFieldGPU gpu(g, 0.0);
    gpu.accumulate(m, mat, H);

    // H should be unchanged
    REQUIRE_THAT(max_rel_diff(H_ref, H, 1e3), WithinAbs(0.0, 1e-10));
}

// ---------------------------------------------------------------------------
// Interfacial DMI
// ---------------------------------------------------------------------------

TEST_CASE("InterfacialDMIFieldGPU: uniform m -> zero field", "[dmi][gpu]") {
    StructuredGrid g(8, 8, 1, 5e-9, 5e-9, 1e-9);
    auto mat = mat_py();
    VectorField3D m(g); m.set_uniform({0, 0, 1});
    VectorField3D H(g); for (Index i=0; i<H.size(); ++i) H[i]={0,0,0};

    InterfacialDMIFieldGPU gpu(g, 2e-3);
    gpu.accumulate(m, mat, H);

    // Interior: zero; edges: finite Rohart-Thiaville BC field (see CPU test).
    REQUIRE(H[g.linear_index(4, 4, 0)].norm() < 1.0);
    Real edge_sum = 0;
    for (Index i = 0; i < H.size(); ++i) edge_sum += H[i].norm();
    REQUIRE(edge_sum > 1e3);

    // Legacy OpenBC mode restores the pre-fix zero field.
    VectorField3D H2(g); for (Index i=0; i<H2.size(); ++i) H2[i]={0,0,0};
    InterfacialDMIFieldGPU gpu_open(g, 2e-3);
    gpu_open.set_open_bc(true);
    gpu_open.accumulate(m, mat, H2);
    double hmax2 = 0;
    for (Index i=0; i<H2.size(); ++i)
        hmax2 = std::max({hmax2, std::abs(H2[i].x), std::abs(H2[i].y), std::abs(H2[i].z)});
    REQUIRE_THAT(hmax2, WithinAbs(0.0, 1.0));
}

TEST_CASE("InterfacialDMIFieldGPU: matches CPU (thin film Neel spiral)", "[dmi][gpu]") {
    StructuredGrid g(12, 10, 1, 5e-9, 5e-9, 1e-9);
    auto mat = mat_py();
    const Real D = 2.5e-3;

    VectorField3D m(g);
    for (Index iy=0; iy<g.ny(); ++iy)
    for (Index ix=0; ix<g.nx(); ++ix) {
        double phi = ix * 0.3 + iy * 0.2;
        m.at(ix,iy,0) = {std::cos(phi)*0.5, std::sin(phi)*0.5,
                         std::cos(0.5*phi)};
        m.at(ix,iy,0) = m.at(ix,iy,0) / m.at(ix,iy,0).norm();
    }

    VectorField3D Hc(g), Hg(g);
    for (Index i=0; i<g.size(); ++i) Hc[i]=Hg[i]={0,0,0};

    InterfacialDMIField    cpu(D);
    InterfacialDMIFieldGPU gpu(g, D);
    cpu.accumulate(m, mat, Hc);
    gpu.accumulate(m, mat, Hg);

    REQUIRE_THAT(max_rel_diff(Hc, Hg, mat.Ms*1e-4), WithinAbs(0.0, micromag::gtol(1e-6, 5e-2)));
}

TEST_CASE("InterfacialDMIFieldGPU: matches CPU (3D body, z-gradient ignored)", "[dmi][gpu]") {
    StructuredGrid g(8, 8, 4, 5e-9, 5e-9, 3e-9);
    auto mat = mat_py();
    const Real D = 1.8e-3;

    VectorField3D m(g);
    for (Index iz=0; iz<g.nz(); ++iz)
    for (Index iy=0; iy<g.ny(); ++iy)
    for (Index ix=0; ix<g.nx(); ++ix) {
        double phi = ix*0.25 + iy*0.15;
        m.at(ix,iy,iz) = {std::sin(phi), 0, std::cos(phi)};
    }

    VectorField3D Hc(g), Hg(g);
    for (Index i=0; i<g.size(); ++i) Hc[i]=Hg[i]={0,0,0};

    InterfacialDMIField    cpu(D);
    InterfacialDMIFieldGPU gpu(g, D);
    cpu.accumulate(m, mat, Hc);
    gpu.accumulate(m, mat, Hg);

    REQUIRE_THAT(max_rel_diff(Hc, Hg, mat.Ms*1e-4), WithinAbs(0.0, micromag::gtol(1e-6, 5e-2)));
}

TEST_CASE("InterfacialDMIFieldGPU: additivity", "[dmi][gpu]") {
    StructuredGrid g(6, 6, 1, 5e-9, 5e-9, 1e-9);
    auto mat = mat_py();
    const Real D = 2e-3;

    VectorField3D m(g);
    for (Index ix=0; ix<g.nx(); ++ix)
    for (Index iy=0; iy<g.ny(); ++iy) {
        double phi = ix*0.3;
        m.at(ix,iy,0) = {std::cos(phi), std::sin(phi), 0};
    }

    VectorField3D H1(g), H2(g);
    for (Index i=0; i<g.size(); ++i) H1[i]=H2[i]={0,0,0};

    InterfacialDMIFieldGPU gpu(g, D);
    gpu.accumulate(m, mat, H1);
    gpu.accumulate(m, mat, H2);
    gpu.accumulate(m, mat, H2);  // H2 = 2*H1

    for (Index i=0; i<g.size(); ++i) {
        if (std::abs(H1[i].x) > 1e3)
            REQUIRE_THAT(H2[i].x, WithinRel(2.0*H1[i].x, 1e-9));
        if (std::abs(H1[i].z) > 1e3)
            REQUIRE_THAT(H2[i].z, WithinRel(2.0*H1[i].z, 1e-9));
    }
}


// ---------------------------------------------------------------------------
// Host accumulate() must honour the per-cell D field (API-consistency
// regression): construct with uniform D = 0 and provide D only per cell -
// the host path must produce the same field as a uniform-D instance.
// ---------------------------------------------------------------------------
TEST_CASE("InterfacialDMIFieldGPU: host accumulate honours per-cell D",
          "[dmi][gpu][percell]") {
    using namespace micromag;
    StructuredGrid g(8, 6, 1, 2e-9, 2e-9, 1e-9);
    Material mat;
    mat.Ms = 8e5; mat.A_exchange = 1.5e-11;

    VectorField3D m(g);
    for (Index i = 0; i < g.size(); ++i) {
        const double t = 0.3 * static_cast<double>(i % 7);
        m[i] = Vec3{std::sin(t), 0.2, std::cos(t)};
        const double n = std::sqrt(m[i].dot(m[i]));
        m[i] = m[i] / n;
    }

    const Real D = 2e-3;
    InterfacialDMIFieldGPU uni(g, D);
    VectorField3D H_uni(g);
    uni.accumulate(m, mat, H_uni);

    InterfacialDMIFieldGPU per(g, 0.0);          // uniform D = 0!
    ScalarField3D D_sf(g), Ms_sf(g);
    for (Index i = 0; i < g.size(); ++i) { D_sf[i] = D; Ms_sf[i] = mat.Ms; }
    per.set_D_field(D_sf, Ms_sf);
    VectorField3D H_per(g);
    per.accumulate(m, mat, H_per);               // must NOT early-return

    double mx = 0.0;
    for (Index i = 0; i < g.size(); ++i)
        for (int c = 0; c < 3; ++c)
            mx = std::max(mx, std::abs((&H_per[i].x)[c] - (&H_uni[i].x)[c]));
    REQUIRE(std::abs(H_uni[0].x) + std::abs(H_uni[0].z) > 0.0);
    REQUIRE_THAT(mx / mat.Ms, Catch::Matchers::WithinAbs(0.0, micromag::gtol(1e-9, 1e-4)));
}


// ---------------------------------------------------------------------------
// set_material_field: DMI must pick up per-cell Ms from a MaterialField3D
// (parity with exchange/anisotropy). Half the grid at 2x Ms -> H halved there.
// ---------------------------------------------------------------------------
TEST_CASE("InterfacialDMIFieldGPU: set_material_field applies per-cell Ms",
          "[dmi][gpu][percell]") {
    using namespace micromag;
    StructuredGrid g(8, 8, 1, 2e-9, 2e-9, 1e-9);
    Material mat; mat.Ms = 8e5; mat.A_exchange = 1.5e-11;   // uniform Ms baseline
    const Real D = 2e-3;

    VectorField3D m(g);
    for (Index i = 0; i < g.size(); ++i) {
        const double t = 0.3 * static_cast<double>(i % 7);
        Vec3 v{std::sin(t), 0.2, std::cos(t)};
        m[i] = v / std::sqrt(v.dot(v));
    }

    // uniform-Ms reference
    InterfacialDMIFieldGPU ref(g, D);
    VectorField3D H_ref(g); ref.accumulate(m, mat, H_ref);

    // per-cell Ms: left half Ms, right half 2*Ms
    MaterialField3D matf(g, mat);
    for (Index j = 0; j < 8; ++j)
        for (Index i = 4; i < 8; ++i)
            matf.Ms_field()[i + 8 * j] = 2 * mat.Ms;
    InterfacialDMIFieldGPU pc(g, D);
    pc.set_material_field(matf);
    REQUIRE(pc.has_D_field());                 // per-cell mode active
    VectorField3D H_pc(g); pc.accumulate(m, mat, H_pc);

    for (Index j = 0; j < 8; ++j)
        for (Index i = 0; i < 8; ++i) {
            const Index idx = i + 8 * j;
            const double f = (i < 4) ? 1.0 : 0.5;   // H ∝ 1/Ms
            for (int c = 0; c < 3; ++c) {
                const double ref_c = (&H_ref[idx].x)[c];
                if (std::abs(ref_c) < 1.0) continue;
                REQUIRE_THAT((&H_pc[idx].x)[c],
                             Catch::Matchers::WithinRel(f * ref_c, gtol(1e-9, 1e-4)));
            }
        }
}

#endif // MICROMAG_CUDA
