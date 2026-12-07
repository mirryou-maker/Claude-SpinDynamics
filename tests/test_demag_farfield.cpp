// test_demag_farfield.cpp — far-field accuracy of the uniform demag pair tensor
// (demag_tensor.hpp): exact Newell near, Gauss–Legendre dipole quadrature for
// centre distance >= demag_far_field_rho() (default 8) x the largest cell size.
//
// Reference: independent high-order composite Gauss–Legendre integration of the
// 6-D box-box dipole integral, reduced exactly to 3-D with the per-axis overlap
// weight w(s) = |[0,a] ∩ [s,s+b]|/a. Valid for non-touching boxes (rho >= 2).

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "micromag/demag.hpp"
#include "micromag/demag_tensor.hpp"
#include "micromag/field.hpp"
#include "micromag/grid.hpp"
#include "micromag/material.hpp"

using namespace micromag;

namespace {

// n-point Gauss–Legendre nodes/weights on [-1,1] (Newton on P_n).
void legendre_rule(int n, std::vector<double>& x, std::vector<double>& w) {
    x.assign(n, 0.0); w.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double z = std::cos(constants::pi * (i + 0.75) / (n + 0.5));
        for (int it = 0; it < 100; ++it) {
            double p0 = 1.0, p1 = z;
            for (int k = 2; k <= n; ++k) {
                const double p2 = ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p0) / k;
                p0 = p1; p1 = p2;
            }
            const double dp = n * (z * p1 - p0) / (z * z - 1.0);
            const double dz = p1 / dp;
            z -= dz;
            if (std::abs(dz) < 1e-16) break;
        }
        double p0 = 1.0, p1 = z;
        for (int k = 2; k <= n; ++k) {
            const double p2 = ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p0) / k;
            p0 = p1; p1 = p2;
        }
        const double dp = n * (z * p1 - p0) / (z * z - 1.0);
        x[i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * dp * dp);
    }
}

void ref_nodes(double a, double b, std::vector<double>& s, std::vector<double>& w) {
    constexpr int NG = 20, NSUB = 4;
    std::vector<double> gx, gw;
    legendre_rule(NG, gx, gw);
    const double br[4] = {-b, std::min(0.0, a - b), std::max(0.0, a - b), a};
    s.clear(); w.clear();
    for (int seg = 0; seg < 3; ++seg) {
        if (!(br[seg + 1] > br[seg])) continue;
        const double hseg = (br[seg + 1] - br[seg]) / NSUB;
        for (int j = 0; j < NSUB; ++j) {
            const double lo = br[seg] + j * hseg, h = 0.5 * hseg;
            for (int i = 0; i < NG; ++i) {
                const double si = lo + (gx[i] + 1.0) * h;
                const double ov = std::max(0.0, std::min(a, si + b) - std::max(0.0, si));
                s.push_back(si);
                w.push_back(gw[i] * h * ov / a);
            }
        }
    }
}

// Reference tensor (xx, yy, zz, xy, xz, yz), target offset (ix dx, iy dy, iz dz).
std::array<double, 6> ref_tensor(int ix, int iy, int iz, double dx, double dy, double dz) {
    std::vector<double> sx, wx, sy, wy, sz, wz;
    ref_nodes(dx, dx, sx, wx);
    ref_nodes(dy, dy, sy, wy);
    ref_nodes(dz, dz, sz, wz);
    long double acc[6] = {0, 0, 0, 0, 0, 0};
    for (std::size_t a = 0; a < sx.size(); ++a) {
        const double rx = ix * dx + sx[a];
        for (std::size_t b = 0; b < sy.size(); ++b) {
            const double ry = iy * dy + sy[b];
            for (std::size_t c = 0; c < sz.size(); ++c) {
                const double rz = iz * dz + sz[c];
                const double r2 = rx * rx + ry * ry + rz * rz;
                const double w  = wx[a] * wy[b] * wz[c] / (r2 * std::sqrt(r2));
                const double w3 = 3.0 * w / r2;
                acc[0] += w - w3 * rx * rx;
                acc[1] += w - w3 * ry * ry;
                acc[2] += w - w3 * rz * rz;
                acc[3] -= w3 * rx * ry;
                acc[4] -= w3 * rx * rz;
                acc[5] -= w3 * ry * rz;
            }
        }
    }
    std::array<double, 6> out{};
    for (int i = 0; i < 6; ++i) out[i] = static_cast<double>(acc[i] / (4.0L * constants::pi));
    return out;
}

std::array<double, 6> arr(const DemagTensor6& T) { return {T.xx, T.yy, T.zz, T.xy, T.xz, T.yz}; }

// max_c |a_c - b_c| / max_c |b_c|
double rel_err(const std::array<double, 6>& a, const std::array<double, 6>& b) {
    double d = 0, s = 0;
    for (int i = 0; i < 6; ++i) { d = std::max(d, std::abs(a[i] - b[i])); s = std::max(s, std::abs(b[i])); }
    return d / s;
}

struct Cell { const char* name; double dx, dy, dz; };
const Cell kCells[] = {{"cubic", 2e-9, 2e-9, 2e-9}, {"flat", 5e-9, 5e-9, 0.3e-9}};

}  // namespace

TEST_CASE("Demag far field: pair tensor vs high-order Gauss reference (near/mid/far)",
          "[demag][farfield]") {
    for (const Cell& c : kCells) {
        const double L = std::max({c.dx, c.dy, c.dz});
        // Offsets (in units of L) along an oblique direction, near → far.
        struct Case { double d; double tol_new; };
        for (const Case cs : {Case{2.0, 1e-9}, Case{3.5, 1e-9}, Case{16.0, 1e-12},
                              Case{30.0, 1e-12}, Case{200.0, 1e-12}}) {
            const int ix = static_cast<int>(std::lround(cs.d * L * 0.80 / c.dx));
            const int iy = static_cast<int>(std::lround(cs.d * L * 0.48 / c.dy));
            const int iz = static_cast<int>(std::lround(cs.d * L * 0.36 / c.dz));
            const auto ref = ref_tensor(ix, iy, iz, c.dx, c.dy, c.dz);
            const auto prod = arr(uniform_pair_tensor(ix, iy, iz, c.dx, c.dy, c.dz, 8.0));
            const auto legacy = arr(uniform_pair_tensor(ix, iy, iz, c.dx, c.dy, c.dz, 0.0));
            const double e_new = rel_err(prod, ref), e_old = rel_err(legacy, ref);
            INFO(c.name << " d=" << cs.d << " offset=(" << ix << "," << iy << "," << iz
                 << ") err production=" << e_new << " legacy Newell=" << e_old);
            CHECK(e_new <= cs.tol_new);
            if (cs.d >= 200.0) CHECK(e_old > 1e-6);   // why the switch exists
        }
    }
}

TEST_CASE("Demag far field: continuity across the switch radius", "[demag][farfield]") {
    // Just inside / at / beyond rho = 8, BOTH the Newell and the quadrature
    // value of the same element are checked against the reference. The
    // quadrature is already exact (<= 1e-12) there, so the kernel jump at the
    // switch is exactly the residual Newell cancellation error just inside it:
    // ~2e-10 for cubic cells, ~6e-8 for flat 5/5/0.3 nm cells (aspect 17).
    for (const Cell& c : kCells) {
        const double L = std::max({c.dx, c.dy, c.dz});
        const bool flat = c.dz < 0.5 * c.dx;
        double worst_jump = 0;
        for (double d : {7.6, 8.0, 8.4}) {
            for (int dir = 0; dir < 3; ++dir) {
                const double ux[3] = {1.0, 0.70710678, 0.6};
                const double uy[3] = {0.0, 0.70710678, 0.6};
                const double uz[3] = {0.0, 0.0, 0.52915026};
                const int ix = static_cast<int>(std::lround(d * L * ux[dir] / c.dx));
                const int iy = static_cast<int>(std::lround(d * L * uy[dir] / c.dy));
                const int iz = static_cast<int>(std::lround(d * L * uz[dir] / c.dz));
                const auto ref = ref_tensor(ix, iy, iz, c.dx, c.dy, c.dz);
                const auto nw = arr(uniform_pair_tensor_newell(ix, iy, iz, c.dx, c.dy, c.dz));
                const int n = demag_ff::order_for_rho(d);
                const auto q = arr(demag_ff::quadrature(ix * c.dx, iy * c.dy, iz * c.dz,
                                                        c.dx, c.dy, c.dz, c.dx, c.dy, c.dz, n));
                const double eq = rel_err(q, ref), en = rel_err(nw, ref), jump = rel_err(q, nw);
                worst_jump = std::max(worst_jump, jump);
                INFO(c.name << " d=" << d << " dir=" << dir << " quad err " << eq
                     << ", Newell err " << en << ", |quad-Newell| " << jump);
                // (at rho = 7.6, below the switch, the quadrature measures 1.05e-12
                // for flat cells; it is not used there in production)
                CHECK(eq < 5e-12);
                CHECK(en < (flat ? 1e-7 : 1e-9));
                CHECK(jump <= en + eq + 1e-15);
            }
        }
        std::printf("[farfield] %s cells: kernel jump at the switch (= Newell error at rho~8) "
                    "<= %.2e\n", c.name, worst_jump);
    }
}

TEST_CASE("Demag far field: global switch and DemagField old-vs-new field", "[demag][farfield]") {
    const double saved = demag_far_field_rho();
    StructuredGrid g(64, 48, 2, 4e-9, 4e-9, 1e-9);
    Material mat = Material::permalloy();
    VectorField3D m(g);
    std::mt19937 rng(3);
    std::normal_distribution<double> nd;
    for (Index i = 0; i < g.size(); ++i) {
        Vec3 v{nd(rng), nd(rng), nd(rng)};
        m[i] = v / std::sqrt(v.dot(v));
    }
    auto field = [&](double rho) {
        set_demag_far_field_rho(rho);
        DemagField d(g);
        REQUIRE(d.far_field_rho() == rho);
        VectorField3D H(g);
        H.set_uniform({0, 0, 0});
        d.accumulate(m, mat, H);
        return H;
    };
    const VectorField3D Hold = field(0.0), Hnew = field(8.0);
    set_demag_far_field_rho(saved);
    double dmax = 0, hmax = 0;
    for (Index i = 0; i < g.size(); ++i) {
        const Vec3 d = Hnew[i] - Hold[i];
        dmax = std::max({dmax, std::abs(d.x), std::abs(d.y), std::abs(d.z)});
        hmax = std::max({hmax, std::abs(Hnew[i].x), std::abs(Hnew[i].y), std::abs(Hnew[i].z)});
    }
    INFO("64x48x2 (4,4,1 nm) random m: max|dH|/max|H| = " << dmax / hmax);
    CHECK(dmax / hmax < 1e-8);   // small grid: the far-field correction is tiny
    CHECK(dmax > 0.0);           // ...but the kernels do differ (switch active)
}
