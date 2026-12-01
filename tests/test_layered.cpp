// Non-uniform layer thickness along z ("Method A") — CPU tests, tag [layered].
//
// Measured errors are printed (std::printf) so the verification table in
// docs/design/layered_z_demag.md can be regenerated from a test run:
//   unit_tests.exe "[layered]"
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include "micromag/anisotropy.hpp"
#include "micromag/demag.hpp"
#include "micromag/demag_layered.hpp"
#include "micromag/demag_periodic.hpp"
#include "micromag/dmi.hpp"
#include "micromag/effective_field.hpp"
#include "micromag/exchange.hpp"
#include "micromag/field.hpp"
#include "micromag/grid.hpp"
#include "micromag/integrator.hpp"
#include "micromag/material.hpp"
#include "micromag/material_field.hpp"
#include "micromag/mfm.hpp"
#include "micromag/ovf_io.hpp"
#include "micromag/spin_torque.hpp"
#include "micromag/surface_anisotropy.hpp"
#include "micromag/thermal_field.hpp"
#include "micromag/zeeman.hpp"

using namespace micromag;

namespace {

constexpr Real NM = 1e-9;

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

Real max_norm(const VectorField3D& H) {
    Real mx = 0;
    for (Index i = 0; i < H.size(); ++i) mx = std::max(mx, H[i].norm());
    return mx;
}

Real max_diff_rel(const VectorField3D& a, const VectorField3D& b) {
    Real d = 0;
    for (Index i = 0; i < a.size(); ++i) d = std::max(d, (a[i] - b[i]).norm());
    return d / max_norm(b);
}

// Aharoni, J. Appl. Phys. 83, 3432 (1998), eq. (1): prism 2a x 2b x 2c, N_z.
double aharoni_Nz(double a, double b, double c) {
    const double r = std::sqrt(a * a + b * b + c * c);
    const double ab = std::sqrt(a * a + b * b), bc = std::sqrt(b * b + c * c),
                 ac = std::sqrt(a * a + c * c);
    const double v = (b * b - c * c) / (2 * b * c) * std::log((r - a) / (r + a))
        + (a * a - c * c) / (2 * a * c) * std::log((r - b) / (r + b))
        + b / (2 * c) * std::log((ab + a) / (ab - a))
        + a / (2 * c) * std::log((ab + b) / (ab - b))
        + c / (2 * a) * std::log((bc - b) / (bc + b))
        + c / (2 * b) * std::log((ac - a) / (ac + a))
        + 2 * std::atan(a * b / (c * r))
        + (a * a * a + b * b * b - 2 * c * c * c) / (3 * a * b * c)
        + (a * a + b * b - 2 * c * c) / (3 * a * b * c) * r
        + c / (a * b) * (ac + bc)
        - (ab * ab * ab + bc * bc * bc + ac * ac * ac) / (3 * a * b * c);
    return v / constants::pi;
}

// High-order reference: tensor-product Gauss–Legendre (n per box axis, 6-D)
// of the point-dipole kernel. Only meaningful for well-separated boxes.
DemagTensor6 gauss6d_reference(int ix, int iy, double dx, double dy,
                               double zt0, double zt1, double zs0, double zs1) {
    static const double x8[8] = {-0.9602898564975363, -0.7966664774136267, -0.5255324099163290,
                                 -0.1834346424956498, 0.1834346424956498, 0.5255324099163290,
                                 0.7966664774136267, 0.9602898564975363};
    static const double w8[8] = {0.1012285362903763, 0.2223810344533745, 0.3137066458778873,
                                 0.3626837833783620, 0.3626837833783620, 0.3137066458778873,
                                 0.2223810344533745, 0.1012285362903763};
    auto node = [](double lo, double len, int i) { return lo + 0.5 * (x8[i] + 1.0) * len; };
    const double tt = zt1 - zt0, ts = zs1 - zs0;
    double N[6] = {0, 0, 0, 0, 0, 0};
    for (int a = 0; a < 8; ++a) for (int b = 0; b < 8; ++b) for (int c = 0; c < 8; ++c) {
        const double px = node(ix * dx, dx, a), py = node(iy * dy, dy, b), pz = node(zt0, tt, c);
        const double wt = w8[a] * w8[b] * w8[c] / 8.0;
        for (int d = 0; d < 8; ++d) for (int e = 0; e < 8; ++e) for (int f = 0; f < 8; ++f) {
            const double rx = px - node(0.0, dx, d), ry = py - node(0.0, dy, e),
                         rz = pz - node(zs0, ts, f);
            const double w = wt * w8[d] * w8[e] * w8[f] / 8.0;
            const double r2 = rx * rx + ry * ry + rz * rz;
            const double i3 = 1.0 / (r2 * std::sqrt(r2)), i5 = 3.0 * i3 / r2;
            N[0] += w * (i3 - i5 * rx * rx); N[1] += w * (i3 - i5 * ry * ry);
            N[2] += w * (i3 - i5 * rz * rz); N[3] -= w * i5 * rx * ry;
            N[4] -= w * i5 * rx * rz;        N[5] -= w * i5 * ry * rz;
        }
    }
    const double s = dx * dy * ts / (4.0 * constants::pi);
    return {N[0] * s, N[1] * s, N[2] * s, N[3] * s, N[4] * s, N[5] * s};
}

double tensor_maxabs(const DemagTensor6& t) {
    return std::max({std::abs(t.xx), std::abs(t.yy), std::abs(t.zz),
                     std::abs(t.xy), std::abs(t.xz), std::abs(t.yz)});
}
double tensor_maxdiff(const DemagTensor6& a, const DemagTensor6& b) {
    return std::max({std::abs(a.xx - b.xx), std::abs(a.yy - b.yy), std::abs(a.zz - b.zz),
                     std::abs(a.xy - b.xy), std::abs(a.xz - b.xz), std::abs(a.yz - b.yz)});
}

}  // namespace

// ---------------------------------------------------------------------------
// Grid
// ---------------------------------------------------------------------------
TEST_CASE("Layered grid: geometry accessors", "[layered][grid]") {
    StructuredGrid g(4, 3, 2 * NM, 3 * NM, {1 * NM, 3 * NM, 2 * NM});
    REQUIRE_FALSE(g.is_uniform_z());
    REQUIRE(g.nz() == 3);
    REQUIRE(g.size() == 36);
    REQUIRE(g.dz(1) == 3 * NM);
    REQUIRE(std::abs(g.z_lower(2) - 4 * NM) < 1e-24);
    REQUIRE(std::abs(g.z_lower(3) - 6 * NM) < 1e-24);
    REQUIRE(std::abs(g.cell_center(1, 2, 1).z - 2.5 * NM) < 1e-24);
    REQUIRE(std::abs(g.cell_center(1, 2, 1).x - 3 * NM) < 1e-24);
    REQUIRE(std::abs(g.cell_volume_layer(2) - 12 * NM * NM * NM) < 1e-36);
    REQUIRE(g.cell_volume_at(g.linear_index(3, 2, 1)) == g.cell_volume_layer(1));
    REQUIRE(std::abs(g.extent().z - 6 * NM) < 1e-24);
    REQUIRE(std::abs(g.total_volume() - 12 * 6 * 6 * 1e-27) < 1e-36);
    // Scalar accessors fail loudly instead of silently returning a wrong value.
    REQUIRE_THROWS_AS(g.dz(), std::logic_error);
    REQUIRE_THROWS_AS(g.cell_volume(), std::logic_error);
    REQUIRE_THROWS_AS(g.require_uniform_z("x"), std::invalid_argument);
    // Invalid input
    REQUIRE_THROWS_AS(StructuredGrid(4, 4, NM, NM, {}), std::invalid_argument);
    REQUIRE_THROWS_AS(StructuredGrid(4, 4, NM, NM, {NM, -NM}), std::invalid_argument);
    REQUIRE_THROWS_AS(StructuredGrid(4, 4, NM, NM, {NM, std::nan("")}), std::invalid_argument);
}

TEST_CASE("Layered grid: equal thicknesses give the classic uniform grid", "[layered][grid]") {
    StructuredGrid a(5, 4, 2e-9, 3e-9, {1.5e-9, 1.5e-9, 1.5e-9});
    StructuredGrid b(5, 4, 3, 2e-9, 3e-9, 1.5e-9);
    REQUIRE(a.is_uniform_z());
    REQUIRE(a.dz() == b.dz());
    REQUIRE(a.cell_volume() == b.cell_volume());
    for (Index k = 0; k < 3; ++k) {
        REQUIRE(a.cell_center(1, 2, k).z == b.cell_center(1, 2, k).z);
        REQUIRE(a.z_lower(k) == b.z_lower(k));
    }
    // Same demag field bitwise (same code path).
    Material mat; mat.Ms = 8e5;
    VectorField3D ma(a), mb(b);
    fill_random(ma, 3); fill_random(mb, 3);
    DemagField da(a), db(b);
    REQUIRE_FALSE(da.is_layered());
    const VectorField3D Ha = field_of(da, ma, mat), Hb = field_of(db, mb, mat);
    for (Index i = 0; i < Ha.size(); ++i) {
        REQUIRE(Ha[i].x == Hb[i].x); REQUIRE(Ha[i].y == Hb[i].y); REQUIRE(Ha[i].z == Hb[i].z);
    }
}

// ---------------------------------------------------------------------------
// T1 — equal thickness: layered algorithm == uniform DemagField
// ---------------------------------------------------------------------------
TEST_CASE("Layered demag T1: equal thickness reproduces DemagField", "[layered][demag]") {
    StructuredGrid g(12, 9, 4, 2.5e-9, 3e-9, 1.7e-9);
    Material mat; mat.Ms = 8e5;
    VectorField3D m(g);
    fill_random(m, 11);
    // Both engines take the far-field switch from demag_far_field_rho():
    // legacy (0) vs legacy compares pure Newell with pure Newell, default vs
    // default compares the switched kernels.
    const double saved = demag_far_field_rho();
    set_demag_far_field_rho(0.0);
    DemagField uni_legacy(g);
    set_demag_far_field_rho(saved);
    DemagField uni(g);
    const VectorField3D Hu = field_of(uni, m, mat);
    const VectorField3D Hu_legacy = field_of(uni_legacy, m, mat);

    LayeredDemagOptions pure; pure.far_field_rho = 0;   // identical tensor arithmetic
    LayeredDemagField lay_pure(g, pure);
    LayeredDemagField lay_def(g);                       // default far-field switch
    const double e_pure = max_diff_rel(field_of(lay_pure, m, mat), Hu_legacy);
    const double e_def  = max_diff_rel(field_of(lay_def,  m, mat), Hu);
    std::printf("[layered] T1 equal thickness 12x9x4: max|dH|/max|H| pure-Newell %.2e, "
                "default(switch rho=8, both engines) %.2e\n", e_pure, e_def);
    CHECK(e_pure < 1e-11);
    CHECK(e_def < 1e-11);
    const double Eu = uni_legacy.energy(m, mat), El = lay_pure.energy(m, mat);
    CHECK(std::abs(Eu - El) / std::abs(Eu) < 1e-11);
}

// ---------------------------------------------------------------------------
// T2 — unequal thickness == volume average of a fine uniform subdivision
// ---------------------------------------------------------------------------
namespace {
struct T2Result { double field; double energy; };
T2Result t2_compare(const std::vector<int>& sub, double h, Index nx, Index ny,
                    double dx, double dy, unsigned seed) {
    std::vector<Real> t;
    for (int s : sub) t.push_back(s * h);
    StructuredGrid gl(nx, ny, dx, dy, t);
    Index nzf = 0;
    for (int s : sub) nzf += s;
    StructuredGrid gf(nx, ny, nzf, dx, dy, h);
    Material mat; mat.Ms = 1.1e6;
    VectorField3D ml(gl), mf(gf);
    fill_random(ml, seed);
    // Piecewise-constant extension of the layered state onto the fine grid.
    Index kf = 0;
    for (Index k = 0; k < gl.nz(); ++k)
        for (int r = 0; r < sub[static_cast<std::size_t>(k)]; ++r, ++kf)
            for (Index j = 0; j < ny; ++j) for (Index i = 0; i < nx; ++i)
                mf.at(i, j, kf) = ml.at(i, j, k);
    DemagField dl(gl), df(gf);
    REQUIRE(dl.is_layered());
    REQUIRE_FALSE(df.is_layered());
    const VectorField3D Hl = field_of(dl, ml, mat), Hf = field_of(df, mf, mat);
    // Sub-layer average of the fine field.
    VectorField3D Havg(gl);
    Havg.set_uniform({0, 0, 0});
    kf = 0;
    for (Index k = 0; k < gl.nz(); ++k) {
        const int s = sub[static_cast<std::size_t>(k)];
        for (int r = 0; r < s; ++r, ++kf)
            for (Index j = 0; j < ny; ++j) for (Index i = 0; i < nx; ++i)
                Havg.at(i, j, k) += Hf.at(i, j, kf) / static_cast<Real>(s);
    }
    const double Ef = df.energy(mf, mat), El = dl.energy(ml, mat);
    return {max_diff_rel(Hl, Havg), std::abs(El - Ef) / std::abs(Ef)};
}
}  // namespace

TEST_CASE("Layered demag T2: unequal layers == fine-grid sub-layer average", "[layered][demag]") {
    const T2Result a = t2_compare({1, 3, 2, 1}, 0.8e-9, 10, 8, 2e-9, 2e-9, 5);
    const T2Result b = t2_compare({5, 1, 2}, 0.6e-9, 7, 11, 3e-9, 1.5e-9, 6);
    std::printf("[layered] T2 (1,3,2,1)x0.8nm 10x8: field %.2e energy %.2e; "
                "(5,1,2)x0.6nm 7x11: field %.2e energy %.2e\n",
                a.field, a.energy, b.field, b.energy);
    CHECK(a.field < 1e-11);  CHECK(a.energy < 1e-11);
    CHECK(b.field < 1e-11);  CHECK(b.energy < 1e-11);
}

// ---------------------------------------------------------------------------
// T3 — Aharoni prism factors from a non-uniform stack
// ---------------------------------------------------------------------------
TEST_CASE("Layered demag T3: stacked prism matches Aharoni", "[layered][demag]") {
    const Index nx = 8, ny = 6;
    const double dx = 5e-9, dy = 4e-9;
    StructuredGrid g(nx, ny, dx, dy, {0.7e-9, 2.1e-9, 1.4e-9, 3.5e-9});
    const double Lx = nx * dx, Ly = ny * dy, Lz = g.extent().z;
    Material mat; mat.Ms = 1e6;
    DemagField d(g);
    double N_num[3];
    for (int c = 0; c < 3; ++c) {
        VectorField3D m(g);
        m.set_uniform({c == 0 ? 1.0 : 0.0, c == 1 ? 1.0 : 0.0, c == 2 ? 1.0 : 0.0});
        const VectorField3D H = field_of(d, m, mat);
        double s = 0;   // volume-averaged -H_c / Ms
        for (Index i = 0; i < H.size(); ++i)
            s += -(c == 0 ? H[i].x : c == 1 ? H[i].y : H[i].z) * g.cell_volume_at(i);
        N_num[c] = s / (mat.Ms * g.total_volume());
    }
    const double Nx = aharoni_Nz(Ly / 2, Lz / 2, Lx / 2);
    const double Ny = aharoni_Nz(Lz / 2, Lx / 2, Ly / 2);
    const double Nz = aharoni_Nz(Lx / 2, Ly / 2, Lz / 2);
    const double err = std::max({std::abs(N_num[0] - Nx), std::abs(N_num[1] - Ny),
                                 std::abs(N_num[2] - Nz)});
    std::printf("[layered] T3 prism (40x24x7.7 nm, 4 unequal layers): N=(%.15f, %.15f, %.15f) "
                "max|N-N_Aharoni| %.2e, trace-1 %.2e\n",
                N_num[0], N_num[1], N_num[2], err, N_num[0] + N_num[1] + N_num[2] - 1.0);
    CHECK(err < 1e-12);
    CHECK(std::abs(aharoni_Nz(1, 1, 1) - 1.0 / 3.0) < 1e-14);
    // Single-box self tensor vs Aharoni (one unequal-box pair evaluated directly).
    const DemagTensor6 T = layered_pair_tensor_newell(0, 0, 3e-9, 2e-9, 0, 5e-9, 0, 5e-9);
    CHECK(std::abs(T.zz - aharoni_Nz(1.5e-9, 1e-9, 2.5e-9)) < 1e-13);
}

// ---------------------------------------------------------------------------
// T4 — reciprocity t_k N^{kl}(r) = t_l N^{lk}(-r) and energy symmetry
// ---------------------------------------------------------------------------
TEST_CASE("Layered demag T4: reciprocity and symmetric energy form", "[layered][demag]") {
    const double dx = 2e-9, dy = 3e-9;
    const double e[4] = {0, 0.5e-9, 3.5e-9, 4.5e-9};   // layers 0.5, 3, 1 nm
    // (a) near pairs, pure Newell: tests the unequal-box formula itself.
    // (b) all pairs, production tensor (Newell for rho < 8, quadrature beyond):
    //     bounded by the 64-term cancellation error just inside rho = 8.
    double worst_near = 0, worst = 0;
    LayeredDemagOptions opt, pure;
    pure.far_field_rho = 0;
    for (int pass = 0; pass < 2; ++pass)
    for (int k = 0; k < 3; ++k) for (int l = 0; l < 3; ++l)
    for (int ix : {0, 1, 3, -2, 7, 30}) for (int iy : {0, 2, -5, 11, 40}) {
        if (pass == 0 && (std::abs(ix) > 2 || std::abs(iy) > 2)) continue;
        const LayeredDemagOptions& o = (pass == 0) ? pure : opt;
        const DemagTensor6 a = layered_pair_tensor(ix, iy, dx, dy, e[k], e[k + 1], e[l], e[l + 1], o);
        const DemagTensor6 b = layered_pair_tensor(-ix, -iy, dx, dy, e[l], e[l + 1], e[k], e[k + 1], o);
        const double tk = e[k + 1] - e[k], tl = e[l + 1] - e[l];
        const DemagTensor6 as{a.xx * tk, a.yy * tk, a.zz * tk, a.xy * tk, a.xz * tk, a.yz * tk};
        const DemagTensor6 bs{b.xx * tl, b.yy * tl, b.zz * tl, b.xy * tl, b.xz * tl, b.yz * tl};
        const double r = tensor_maxdiff(as, bs) / tensor_maxabs(as);
        (pass == 0 ? worst_near : worst) = std::max(pass == 0 ? worst_near : worst, r);
    }
    // Field level: sum_i V_i M1_i . H(M2)_i == sum_i V_i M2_i . H(M1)_i
    StructuredGrid g(9, 7, dx, dy, {0.5e-9, 3e-9, 1e-9});
    Material mat; mat.Ms = 1;
    VectorField3D m1(g), m2(g);
    fill_random(m1, 21); fill_random(m2, 22);
    DemagField d(g);
    const VectorField3D H1 = field_of(d, m1, mat), H2 = field_of(d, m2, mat);
    double s12 = 0, s21 = 0, sabs = 0;
    for (Index i = 0; i < g.size(); ++i) {
        s12 += m1[i].dot(H2[i]) * g.cell_volume_at(i);
        s21 += m2[i].dot(H1[i]) * g.cell_volume_at(i);
        sabs += std::abs(m1[i].dot(H2[i])) * g.cell_volume_at(i);
    }
    std::printf("[layered] T4 reciprocity max rel: near pairs (Newell) %.2e, all pairs "
                "(production) %.2e; bilinear-form asymmetry %.2e\n",
                worst_near, worst, std::abs(s12 - s21) / sabs);
    // 1e-12 is at the cancellation floor of the unequal-box Newell sum for the
    // 6:1 layer-thickness ratio here: MSVC gives ~9e-13, GCC 15 1.09e-12.
    CHECK(worst_near < 5e-12);
    CHECK(worst < 1e-9);
    CHECK(std::abs(s12 - s21) / sabs < 1e-12);
}

// ---------------------------------------------------------------------------
// Far field: 64-term Newell cancellation vs the quadrature switch
// ---------------------------------------------------------------------------
TEST_CASE("Layered demag: far-field pair tensor accuracy", "[layered][demag][farfield]") {
    const double h = 1e-9;
    struct Case { double dx, tt, ts; };
    const Case cases[] = {{1, 1, 1}, {1, 3, 1}, {4, 1, 1}, {5, 0.3, 0.3}};
    LayeredDemagOptions opt;
    double worst_prod = 0;
    for (const Case& c : cases) {
        for (int R : {12, 32, 64, 128, 256}) {
            const int ix = (int)std::lround(0.8 * R), iy = (int)std::lround(0.6 * R);
            const double zt0 = 0.4 * c.tt * h;
            const DemagTensor6 ref = gauss6d_reference(ix, iy, c.dx * h, c.dx * h,
                                                       zt0, zt0 + c.tt * h, 0, c.ts * h);
            const DemagTensor6 prod = layered_pair_tensor(ix, iy, c.dx * h, c.dx * h,
                                                          zt0, zt0 + c.tt * h, 0, c.ts * h, opt);
            const DemagTensor6 nw = layered_pair_tensor_newell(ix, iy, c.dx * h, c.dx * h,
                                                               zt0, zt0 + c.tt * h, 0, c.ts * h);
            const double big = tensor_maxabs(ref);
            const double ep = tensor_maxdiff(prod, ref) / big;
            const double en = tensor_maxdiff(nw, ref) / big;
            // point dipole (centre-to-centre)
            const double rx = ix * c.dx * h, ry = iy * c.dx * h,
                         rz = zt0 + 0.5 * c.tt * h - 0.5 * c.ts * h;
            const double r2 = rx * rx + ry * ry + rz * rz, r = std::sqrt(r2);
            const double V = c.dx * c.dx * c.ts * h * h * h / (4 * constants::pi);
            const DemagTensor6 pd{V * (1 / (r2 * r) - 3 * rx * rx / (r2 * r2 * r)),
                                  V * (1 / (r2 * r) - 3 * ry * ry / (r2 * r2 * r)),
                                  V * (1 / (r2 * r) - 3 * rz * rz / (r2 * r2 * r)),
                                  -3 * V * rx * ry / (r2 * r2 * r), -3 * V * rx * rz / (r2 * r2 * r),
                                  -3 * V * ry * rz / (r2 * r2 * r)};
            const double ed = tensor_maxdiff(pd, ref) / big;
            std::printf("[layered] far-field dx=%g t=%g/%g R=%3d cells: production %.1e  "
                        "Newell-64 %.1e  point-dipole %.1e\n", c.dx, c.tt, c.ts, R, ep, en, ed);
            worst_prod = std::max(worst_prod, ep);
        }
    }
    CHECK(worst_prod < 1e-9);
}

TEST_CASE("Layered demag: 256x256 field, layered (equal t) vs uniform DemagField",
          "[layered][demag][farfield][.slow]") {
    // Equal thickness → identical physics. Since 2026-12 the uniform
    // DemagField uses the same far-field switch as the layered path; the
    // legacy (pure-Newell, demag_far_field_rho = 0) uniform kernel is kept
    // for comparison.
    StructuredGrid g(256, 256, 2, 4e-9, 4e-9, 2e-9);
    Material mat; mat.Ms = 8e5;
    VectorField3D m(g);
    fill_random(m, 77);
    const double saved = demag_far_field_rho();
    set_demag_far_field_rho(0.0);
    DemagField uni_legacy(g);
    set_demag_far_field_rho(saved);
    DemagField uni(g);
    const VectorField3D Hu = field_of(uni, m, mat), Hul = field_of(uni_legacy, m, mat);
    LayeredDemagOptions pure; pure.far_field_rho = 0;
    LayeredDemagField lp(g, pure), ld(g);
    const VectorField3D Hp = field_of(lp, m, mat), Hd = field_of(ld, m, mat);
    const double e_pure = max_diff_rel(Hp, Hul), e_def = max_diff_rel(Hd, Hu);
    const double e_legacy = max_diff_rel(Hd, Hul);
    // Uniform m: the far field matters coherently.
    VectorField3D mu(g); mu.set_uniform({1, 0, 0});
    const double e_unif = max_diff_rel(field_of(ld, mu, mat), field_of(uni, mu, mat));
    const double e_unif_legacy = max_diff_rel(field_of(ld, mu, mat), field_of(uni_legacy, mu, mat));
    std::printf("[layered] 256x256x2: max|dH|/max|H| layered-pure vs uniform-legacy %.2e; "
                "layered-default vs uniform-default %.2e (random m), %.2e (uniform m); "
                "layered-default vs uniform-legacy %.2e (random m), %.2e (uniform m)\n",
                e_pure, e_def, e_unif, e_legacy, e_unif_legacy);
    // Both pure-Newell paths carry far-field cancellation noise (per-element
    // errors of 1e-3..1e-1 beyond ~128 cells, see test_demag_farfield.cpp),
    // arranged differently → they agree only to ~1e-8. With the switch on both
    // engines the far elements are 1e-13-accurate, so the two agree to
    // round-off; e_legacy is the legacy uniform kernel's far-field error (~1e-6).
    CHECK(e_pure < 1e-7);
    CHECK(e_def < 1e-10);
    CHECK(e_unif < 1e-10);
    CHECK(e_legacy < 1e-5);
}

// ---------------------------------------------------------------------------
// Exchange: energy consistency and graded-mesh convergence (1-D Bloch wall)
// ---------------------------------------------------------------------------
TEST_CASE("Layered exchange: field is the exact energy gradient", "[layered][exchange]") {
    StructuredGrid g(3, 2, 2e-9, 2e-9, {0.5e-9, 1.5e-9, 1e-9, 3e-9});
    Material mat; mat.Ms = 8e5; mat.A_exchange = 1.3e-11;
    VectorField3D m(g);
    fill_random(m, 9);
    ExchangeField ex;
    const VectorField3D H = field_of(ex, m, mat);
    // dE/dm_i = -mu0 Ms V_i H_i  (unconstrained Cartesian derivative)
    double worst = 0;
    for (Index i = 0; i < g.size(); ++i) {
        for (int c = 0; c < 3; ++c) {
            const double eps = 1e-6;
            VectorField3D mp = m, mm = m;
            (c == 0 ? mp[i].x : c == 1 ? mp[i].y : mp[i].z) += eps;
            (c == 0 ? mm[i].x : c == 1 ? mm[i].y : mm[i].z) -= eps;
            const double dE = (ex.energy(mp, mat) - ex.energy(mm, mat)) / (2 * eps);
            const double Hc = (c == 0 ? H[i].x : c == 1 ? H[i].y : H[i].z);
            const double pred = -constants::mu_0 * mat.Ms * g.cell_volume_at(i) * Hc;
            worst = std::max(worst, std::abs(dE - pred) / (std::abs(pred) + 1e-30));
        }
    }
    // energy density integrates to the energy
    const ScalarField3D ed = ex.energy_density(m, mat);
    double Ed = 0;
    for (Index i = 0; i < g.size(); ++i) Ed += ed[i] * g.cell_volume_at(i);
    const double E = ex.energy(m, mat);
    std::printf("[layered] exchange gradient consistency max rel %.2e; sum(e V)/E-1 %.2e\n",
                worst, Ed / E - 1);
    CHECK(worst < 1e-6);
    CHECK(std::abs(Ed / E - 1) < 1e-12);
}

namespace {
// Relax a 1-D Bloch wall along z (easy axis x, m in the xy plane, end cells
// pinned at theta = 0 / pi) with the production ExchangeField and
// UniaxialAnisotropyField on a layered 1x1xn grid. Returns {max theta error vs
// 2 atan(exp(z/Delta)), wall energy relative error vs 4 sqrt(AK)}.
std::pair<double, double> bloch_wall(const std::vector<Real>& t) {
    const double A = 1.3e-11, K = 5e5, D = std::sqrt(A / K);
    StructuredGrid g(1, 1, 1e-9, 1e-9, t);
    const Index n = g.nz();
    Material mat; mat.Ms = 8e5; mat.A_exchange = A; mat.K_uniaxial = K; mat.easy_axis = {1, 0, 0};
    std::vector<double> zc(static_cast<std::size_t>(n));
    for (Index k = 0; k < n; ++k) zc[(std::size_t)k] = g.cell_center(0, 0, k).z;
    const double mid = 0.5 * (zc.front() + zc.back());
    for (auto& z : zc) z -= mid;
    std::vector<double> th(static_cast<std::size_t>(n));
    for (Index k = 0; k < n; ++k)
        th[(std::size_t)k] = 2 * std::atan(std::exp(zc[(std::size_t)k] / D)) + 0.05 * std::sin(zc[(std::size_t)k] / D);
    th.front() = 0; th.back() = constants::pi;
    ExchangeField ex; UniaxialAnisotropyField an;
    VectorField3D m(g), H(g);
    auto grad = [&](const std::vector<double>& x, std::vector<double>& gr) {
        for (Index k = 0; k < n; ++k) m[k] = {std::cos(x[(std::size_t)k]), std::sin(x[(std::size_t)k]), 0};
        H.set_uniform({0, 0, 0});
        ex.accumulate(m, mat, H); an.accumulate(m, mat, H);
        for (Index k = 0; k < n; ++k) {
            const Vec3 et{-std::sin(x[(std::size_t)k]), std::cos(x[(std::size_t)k]), 0};
            gr[(std::size_t)k] = (k == 0 || k == n - 1) ? 0.0
                : -constants::mu_0 * mat.Ms * g.cell_volume_at(k) * H[k].dot(et);
        }
    };
    // Barzilai–Borwein gradient descent on the discrete energy.
    std::vector<double> gr(th.size()), gp(th.size()), xp(th.size());
    grad(th, gr);
    double g0 = 0;
    for (double v : gr) g0 = std::max(g0, std::abs(v));
    double step = 1e-3 / g0;   // first step: at most 1e-3 rad
    for (int it = 0; it < 200000; ++it) {
        xp = th; gp = gr;
        for (std::size_t k = 0; k < th.size(); ++k) th[k] -= step * gr[k];
        grad(th, gr);
        double sy = 0, ss = 0, gmax = 0;
        for (std::size_t k = 0; k < th.size(); ++k) {
            const double s = th[k] - xp[k], y = gr[k] - gp[k];
            sy += s * y; ss += s * s; gmax = std::max(gmax, std::abs(gr[k]));
        }
        if (sy > 0) step = ss / sy;
        if (gmax < 1e-15 * g0) break;
    }
    double err = 0;
    for (Index k = 0; k < n; ++k)
        err = std::max(err, std::abs(th[(std::size_t)k] - 2 * std::atan(std::exp(zc[(std::size_t)k] / D))));
    for (Index k = 0; k < n; ++k) m[k] = {std::cos(th[(std::size_t)k]), std::sin(th[(std::size_t)k]), 0};
    // UniaxialAnisotropyField energy is -K cos^2: add K*V_total to get K sin^2.
    const double sigma = (ex.energy(m, mat) + an.energy(m, mat) + K * g.total_volume())
                         / (g.dx() * g.dy());
    return {err, std::abs(sigma - 4 * std::sqrt(A * K)) / (4 * std::sqrt(A * K))};
}
}  // namespace

TEST_CASE("Layered exchange: Bloch wall converges at 2nd order on graded meshes",
          "[layered][exchange]") {
    const double A = 1.3e-11, K = 5e5, D = std::sqrt(A / K), L = 24 * D;
    std::vector<std::pair<double, double>> alt, grd;
    for (int n : {64, 128, 256}) {
        std::vector<Real> t1;      // alternating 1:3 thickness jumps everywhere
        for (int k = 0; k < n; ++k) t1.push_back((k % 2 ? 3.0 : 1.0) * L / (2.0 * n));
        std::vector<Real> t2;      // smooth geometric grading, fine at the centre
        const int half = n / 2; const double q = 1.0 + 2.6 / half;
        double sum = 0;
        for (int k = 0; k < half; ++k) sum += 2 * std::pow(q, k);
        for (int k = half - 1; k >= 0; --k) t2.push_back(std::pow(q, k) / sum * L);
        for (int k = 0; k < half; ++k) t2.push_back(std::pow(q, k) / sum * L);
        alt.push_back(bloch_wall(t1));
        grd.push_back(bloch_wall(t2));
        std::printf("[layered] Bloch wall n=%3d  alt-1:3 theta %.2e E %.2e | graded theta %.2e E %.2e\n",
                    n, alt.back().first, alt.back().second, grd.back().first, grd.back().second);
    }
    for (std::size_t i = 1; i < alt.size(); ++i) {
        const double oa = std::log2(alt[i - 1].second / alt[i].second);
        const double og = std::log2(grd[i - 1].second / grd[i].second);
        const double ota = std::log2(alt[i - 1].first / alt[i].first);
        const double otg = std::log2(grd[i - 1].first / grd[i].first);
        std::printf("[layered] Bloch wall order (step %zu): energy alt %.2f graded %.2f; "
                    "theta alt %.2f graded %.2f\n", i, oa, og, ota, otg);
        CHECK(oa > 1.8); CHECK(og > 1.8); CHECK(otg > 1.8);
    }
    CHECK(alt.back().first < 2e-3);
}

// ---------------------------------------------------------------------------
// Other supported fields on a layered grid
// ---------------------------------------------------------------------------
TEST_CASE("Layered grid: Zeeman/anisotropy energies and mean magnetisation use V_k",
          "[layered]") {
    StructuredGrid g(4, 4, 2e-9, 2e-9, {1e-9, 3e-9});
    Material mat; mat.Ms = 1e6; mat.K_uniaxial = 2e5; mat.easy_axis = {0, 0, 1};
    VectorField3D m(g);
    for (Index i = 0; i < g.size(); ++i)
        m[i] = (i < 16) ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
    ZeemanField z({0, 0, 1e5});
    const double Ez = z.energy(m, mat);
    // only layer 0 (t = 1 nm) has m || H
    CHECK(std::abs(Ez - (-constants::mu_0 * 1e6 * 1e5 * 16 * 4e-27)) < 1e-12 * std::abs(Ez));
    UniaxialAnisotropyField an;
    CHECK(std::abs(an.energy(m, mat) - (-2e5 * 16 * 4e-27)) < 1e-30);
    const Vec3 mm = mean_magnetization(m);
    CHECK(std::abs(mm.z - 0.25) < 1e-15);   // thickness-weighted
    CHECK(std::abs(mm.x - 0.75) < 1e-15);
    // energy density integrates to energy (demag)
    DemagField d(g);
    const ScalarField3D ed = d.energy_density(m, mat);
    double s = 0;
    for (Index i = 0; i < g.size(); ++i) s += ed[i] * g.cell_volume_at(i);
    CHECK(std::abs(s / d.energy(m, mat) - 1) < 1e-12);
}

TEST_CASE("Layered thermal field: sigma per layer scales as 1/sqrt(t_k)", "[layered][thermal]") {
    StructuredGrid g(64, 64, 2e-9, 2e-9, {1e-9, 3e-9});
    Material mat; mat.Ms = 8e5; mat.alpha = 0.1;
    const double T = 300, dt = 1e-13;
    ThermalField th(g, T, dt, 1234);
    double s2[2] = {0, 0};
    long cnt[2] = {0, 0};
    VectorField3D m(g); m.set_uniform({0, 0, 1});
    for (int rep = 0; rep < 8; ++rep) {
        th.resample(mat);
        VectorField3D H(g); H.set_uniform({0, 0, 0});
        th.accumulate(m, mat, H);
        for (Index i = 0; i < g.size(); ++i) {
            const int k = (int)(i / (64 * 64));
            s2[k] += H[i].x * H[i].x + H[i].y * H[i].y + H[i].z * H[i].z;
            cnt[k] += 3;
        }
    }
    const double sig0 = std::sqrt(s2[0] / cnt[0]), sig1 = std::sqrt(s2[1] / cnt[1]);
    const double ref0 = ThermalField::sigma_layer(T, dt, mat, g, 0);
    const double ref1 = ThermalField::sigma_layer(T, dt, mat, g, 1);
    std::printf("[layered] thermal sigma: layer0 %.4e (theory %.4e), layer1 %.4e (theory %.4e), "
                "ratio %.4f (sqrt3 = %.4f)\n", sig0, ref0, sig1, ref1, sig0 / sig1, std::sqrt(3.0));
    CHECK(std::abs(ref0 / ref1 - std::sqrt(3.0)) < 1e-12);
    CHECK(std::abs(sig0 / ref0 - 1) < 0.01);
    CHECK(std::abs(sig1 / ref1 - 1) < 0.01);
    // sigma_layer agrees with the uniform-grid formula
    StructuredGrid gu(4, 4, 2, 2e-9, 2e-9, 3e-9);
    CHECK(ThermalField::sigma_layer(T, dt, mat, gu, 1) == ThermalField::sigma(T, dt, mat, gu));
}

// ---------------------------------------------------------------------------
// Guards: unsupported features reject a layered grid with invalid_argument
// ---------------------------------------------------------------------------
TEST_CASE("Layered grid: unsupported features reject non-uniform z", "[layered][guard]") {
    StructuredGrid g(8, 8, 2e-9, 2e-9, {1e-9, 2e-9});
    Material mat;
    VectorField3D m(g); m.set_uniform({0, 0, 1});
    VectorField3D H(g); H.set_uniform({0, 0, 0});
    REQUIRE_THROWS_AS(DemagFieldPeriodic(g), std::invalid_argument);
    REQUIRE_THROWS_AS(MFMImage(g, 10e-9), std::invalid_argument);
    REQUIRE_THROWS_AS(save_ovf("layered_guard_should_not_exist.ovf", m), std::invalid_argument);
    BulkDMIField bd(1e-3);
    REQUIRE_THROWS_AS(bd.accumulate(m, mat, H), std::invalid_argument);
    REQUIRE_THROWS_AS(bd.energy(m, mat), std::invalid_argument);
    ZhangLiSTT zl({1e11, 0, 0}, 0.5, 0.05);
    REQUIRE_THROWS_AS(zl.accumulate(m, mat, H), std::invalid_argument);
    SurfaceAnisotropyField sa(1e-3);
    REQUIRE_THROWS_AS(sa.accumulate(m, mat, H), std::invalid_argument);
    // Supported in-plane-only DMI works
    InterfacialDMIField id(1e-3);
    REQUIRE_NOTHROW(id.accumulate(m, mat, H));
    REQUIRE_NOTHROW(id.energy(m, mat));
}

