#include "micromag/demag_layered.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <fftw3.h>

#include "micromag/demag.hpp"
#include "micromag/material_field.hpp"

namespace micromag {

namespace {

constexpr double kFourPi = 4.0 * constants::pi;

inline void put_wrapped(std::vector<double>& buf, Index px, Index py,
                        Index ix, Index iy, double v) {
    const Index x = (ix < 0) ? ix + px : ix;
    const Index y = (iy < 0) ? iy + py : iy;
    buf[static_cast<std::size_t>(x + px * y)] = v;
}

}  // namespace

// ---------------------------------------------------------------------------
// Real-space pair tensors
// ---------------------------------------------------------------------------
DemagTensor6 layered_pair_tensor_newell(int ix, int iy, double dx, double dy,
                                        double zt0, double zt1,
                                        double zs0, double zs1) {
    const double zt[2] = {zt0, zt1};
    const double zs[2] = {zs0, zs1};
    double xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
    for (int ia = 0; ia <= 1; ++ia)
    for (int id = 0; id <= 1; ++id) {
        const double x = static_cast<double>(ix + ia - id) * dx;
        for (int ib = 0; ib <= 1; ++ib)
        for (int ie = 0; ie <= 1; ++ie) {
            const double y = static_cast<double>(iy + ib - ie) * dy;
            for (int ic = 0; ic <= 1; ++ic)
            for (int ig = 0; ig <= 1; ++ig) {
                const double z = zt[ic] - zs[ig];
                const double s = ((ia + id + ib + ie + ic + ig) % 2 == 0) ? 1.0 : -1.0;
                xx += s * DemagField::newell_f(x, y, z);
                yy += s * DemagField::newell_f(y, x, z);
                zz += s * DemagField::newell_f(z, y, x);
                xy += s * DemagField::newell_g(x, y, z);
                xz += s * DemagField::newell_g(x, z, y);
                yz += s * DemagField::newell_g(y, z, x);
            }
        }
    }
    const double norm = 1.0 / (kFourPi * dx * dy * (zt1 - zt0));
    return {xx * norm, yy * norm, zz * norm, xy * norm, xz * norm, yz * norm};
}

DemagTensor6 layered_pair_tensor_quadrature(int ix, int iy, double dx, double dy,
                                            double zt0, double zt1,
                                            double zs0, double zs1, int n) {
    if (n < 3 || n > 5)
        throw std::invalid_argument("layered_pair_tensor_quadrature: n must be 3, 4 or 5");
    // Shared implementation (demag_tensor.hpp): target box offset by
    // (ix*dx, iy*dy, zt0 - zs0) from the source box.
    return demag_ff::quadrature(static_cast<double>(ix) * dx, static_cast<double>(iy) * dy,
                                zt0 - zs0, dx, dy, zt1 - zt0, dx, dy, zs1 - zs0, n);
}

DemagTensor6 layered_pair_tensor(int ix, int iy, double dx, double dy,
                                 double zt0, double zt1,
                                 double zs0, double zs1,
                                 const LayeredDemagOptions& opt) {
    if (opt.far_field_rho > 0) {
        const double X = static_cast<double>(ix) * dx;
        const double Y = static_cast<double>(iy) * dy;
        const double Z = 0.5 * (zt0 + zt1) - 0.5 * (zs0 + zs1);
        const double L = std::max(std::max(dx, dy), std::max(zt1 - zt0, zs1 - zs0));
        const double rho = demag_ff::rho(X, Y, Z, L);
        if (rho >= opt.far_field_rho) {
            const int n = demag_ff::order_for_rho(rho);
            return layered_pair_tensor_quadrature(ix, iy, dx, dy, zt0, zt1, zs0, zs1, n);
        }
    }
    return layered_pair_tensor_newell(ix, iy, dx, dy, zt0, zt1, zs0, zs1);
}

// ---------------------------------------------------------------------------
// Kernel builder
// ---------------------------------------------------------------------------
LayeredDemagKernel build_layered_demag_kernel(const StructuredGrid& grid,
                                              const LayeredDemagOptions& opt) {
    LayeredDemagKernel K;
    K.nx = grid.nx(); K.ny = grid.ny(); K.nz = grid.nz();
    K.px = 2 * K.nx;  K.py = 2 * K.ny;
    K.fft_nx = K.px / 2 + 1;
    K.csz = static_cast<std::size_t>(K.py * K.fft_nx);
    K.t = grid.dz_layers();

    std::vector<double> edges(static_cast<std::size_t>(K.nz + 1));
    for (Index k = 0; k <= K.nz; ++k) edges[static_cast<std::size_t>(k)] = grid.z_lower(k);

    const double dx = grid.dx(), dy = grid.dy();
    const std::size_t rsz = static_cast<std::size_t>(K.px * K.py);
    K.data.assign(K.n_pairs() * 6 * K.csz, 0.0);

    double* rin = fftw_alloc_real(rsz);
    fftw_complex* cout = fftw_alloc_complex(K.csz);
    if (!rin || !cout) {
        fftw_free(rin); fftw_free(cout);
        throw std::runtime_error("build_layered_demag_kernel: FFTW allocation failed");
    }
    fftw_plan plan = fftw_plan_dft_r2c_2d(static_cast<int>(K.py), static_cast<int>(K.px),
                                          rin, cout, FFTW_ESTIMATE);
    if (!plan) {
        fftw_free(rin); fftw_free(cout);
        throw std::runtime_error("build_layered_demag_kernel: FFTW plan creation failed");
    }

    // Parities under in-plane mirroring (target/source boxes share dx, dy):
    //  xx, yy, zz even/even; xy odd/odd; xz odd(x)/even(y); yz even(x)/odd(y).
    const int sx[6] = {+1, +1, +1, -1, -1, +1};
    const int sy[6] = {+1, +1, +1, -1, +1, -1};

    std::vector<std::vector<double>> real6(6, std::vector<double>(rsz, 0.0));
    const Index nxy = K.nx * K.ny;

    for (Index k = 0; k < K.nz; ++k)
    for (Index l = k; l < K.nz; ++l) {
        const double zt0 = edges[static_cast<std::size_t>(k)];
        const double zt1 = edges[static_cast<std::size_t>(k + 1)];
        const double zs0 = edges[static_cast<std::size_t>(l)];
        const double zs1 = edges[static_cast<std::size_t>(l + 1)];
        for (auto& r : real6) std::fill(r.begin(), r.end(), 0.0);

        // Each (ix,iy) writes its own up-to-4 mirrored slots → race-free.
        #pragma omp parallel for schedule(dynamic, 64) if(nxy > 256)
        for (Index e = 0; e < nxy; ++e) {
            const int ix = static_cast<int>(e % K.nx);
            const int iy = static_cast<int>(e / K.nx);
            const DemagTensor6 T = layered_pair_tensor(ix, iy, dx, dy,
                                                       zt0, zt1, zs0, zs1, opt);
            const double v[6] = {T.xx, T.yy, T.zz, T.xy, T.xz, T.yz};
            for (int c = 0; c < 6; ++c) {
                for (int mx = 0; mx <= 1; ++mx)
                for (int my = 0; my <= 1; ++my) {
                    if (mx && ix == 0) continue;
                    if (my && iy == 0) continue;
                    const double sgn = (mx ? sx[c] : 1) * (my ? sy[c] : 1);
                    put_wrapped(real6[static_cast<std::size_t>(c)], K.px, K.py,
                                mx ? -ix : ix, my ? -iy : iy, sgn * v[c]);
                }
            }
        }

        const std::size_t p = K.pair_index(k, l);
        for (int c = 0; c < 6; ++c) {
            std::copy(real6[static_cast<std::size_t>(c)].begin(),
                      real6[static_cast<std::size_t>(c)].end(), rin);
            fftw_execute(plan);
            double* dst = K.data.data() + (p * 6 + static_cast<std::size_t>(c)) * K.csz;
            const int part = (c < 4) ? 0 : 1;   // real part / imaginary part
            for (std::size_t q = 0; q < K.csz; ++q) dst[q] = cout[q][part];
        }
    }

    fftw_destroy_plan(plan);
    fftw_free(rin);
    fftw_free(cout);
    return K;
}

// ---------------------------------------------------------------------------
// LayeredDemagField (CPU)
// ---------------------------------------------------------------------------
LayeredDemagField::LayeredDemagField(const StructuredGrid& grid,
                                     const LayeredDemagOptions& opt)
    : K_(build_layered_demag_kernel(grid, opt)) {
    rsz_ = static_cast<std::size_t>(K_.px * K_.py);
    const std::size_t nb = static_cast<std::size_t>(3 * K_.nz);
    rbuf_.assign(nb * rsz_, 0.0);
    mf_.assign(nb * K_.csz, {0.0, 0.0});
    hf_.assign(nb * K_.csz, {0.0, 0.0});

    fftw_threads_setup();

    const int n[2] = {static_cast<int>(K_.py), static_cast<int>(K_.px)};
    const int howmany = static_cast<int>(nb);
    plan_fwd_ = FFTWPlan(fftw_plan_many_dft_r2c(
        2, n, howmany,
        rbuf_.data(), nullptr, 1, static_cast<int>(rsz_),
        reinterpret_cast<fftw_complex*>(mf_.data()), nullptr, 1, static_cast<int>(K_.csz),
        FFTW_ESTIMATE));
    plan_inv_ = FFTWPlan(fftw_plan_many_dft_c2r(
        2, n, howmany,
        reinterpret_cast<fftw_complex*>(hf_.data()), nullptr, 1, static_cast<int>(K_.csz),
        rbuf_.data(), nullptr, 1, static_cast<int>(rsz_),
        FFTW_ESTIMATE));
    if (!plan_fwd_ || !plan_inv_)
        throw std::runtime_error("LayeredDemagField: FFTW plan creation failed");
}

LayeredDemagField::~LayeredDemagField() = default;

void LayeredDemagField::accumulate(const VectorField3D& m, const Material& mat,
                                   VectorField3D& H_out) const {
    accumulate_ms(m, mat.Ms, matf_, H_out);
}

void LayeredDemagField::accumulate_ms(const VectorField3D& m, double Ms_uniform,
                                      const MaterialField3D* matf,
                                      VectorField3D& H_out) const {
    const Index nx = K_.nx, ny = K_.ny, nz = K_.nz, px = K_.px;
    const std::size_t csz = K_.csz, rsz = rsz_;
    const Index N = nx * ny * nz;

    // 1. Pack Ms*m into the zero-padded per-(component, layer) planes.
    std::fill(rbuf_.begin(), rbuf_.end(), 0.0);
    #pragma omp parallel for schedule(static) if(N > 4096)
    for (Index idx = 0; idx < N; ++idx) {
        const Index i = idx % nx;
        const Index r = idx / nx;
        const Index j = r % ny;
        const Index k = r / ny;
        const double Ms = matf ? matf->Ms(idx) : Ms_uniform;
        const Vec3& v = m[idx];
        const std::size_t off = static_cast<std::size_t>(i + px * j);
        rbuf_[static_cast<std::size_t>(0 * nz + k) * rsz + off] = Ms * v.x;
        rbuf_[static_cast<std::size_t>(1 * nz + k) * rsz + off] = Ms * v.y;
        rbuf_[static_cast<std::size_t>(2 * nz + k) * rsz + off] = Ms * v.z;
    }

    // 2. Forward 2-D FFTs (3*nz transforms in one plan).
    fftw_execute(plan_fwd_.get());

    // 3. Layer-pair tensor product in Fourier space: Hf_k = -sum_l K^{kl} Mf_l.
    const std::complex<double> I(0.0, 1.0);
    const double* D = K_.data.data();
    #pragma omp parallel for schedule(static) if(csz > 2048)
    for (std::ptrdiff_t qq = 0; qq < static_cast<std::ptrdiff_t>(csz); ++qq) {
        const std::size_t q = static_cast<std::size_t>(qq);
        for (Index k = 0; k < nz; ++k) {
            std::complex<double> hx(0), hy(0), hz(0);
            for (Index l = 0; l < nz; ++l) {
                std::size_t p; double f, so;
                if (k <= l) { p = K_.pair_index(k, l); f = 1.0;  so = 1.0; }
                else        { p = K_.pair_index(l, k);
                              f = K_.t[static_cast<std::size_t>(l)] / K_.t[static_cast<std::size_t>(k)];
                              so = -1.0; }
                const double* B = D + p * 6 * csz + q;
                const double kxx = f * B[0 * csz], kyy = f * B[1 * csz];
                const double kzz = f * B[2 * csz], kxy = f * B[3 * csz];
                const double ixz = f * so * B[4 * csz], iyz = f * so * B[5 * csz];
                const std::complex<double> Mx = mf_[static_cast<std::size_t>(0 * nz + l) * csz + q];
                const std::complex<double> My = mf_[static_cast<std::size_t>(1 * nz + l) * csz + q];
                const std::complex<double> Mz = mf_[static_cast<std::size_t>(2 * nz + l) * csz + q];
                hx += kxx * Mx + kxy * My + I * (ixz * Mz);
                hy += kxy * Mx + kyy * My + I * (iyz * Mz);
                hz += I * (ixz * Mx + iyz * My) + kzz * Mz;
            }
            hf_[static_cast<std::size_t>(0 * nz + k) * csz + q] = -hx;
            hf_[static_cast<std::size_t>(1 * nz + k) * csz + q] = -hy;
            hf_[static_cast<std::size_t>(2 * nz + k) * csz + q] = -hz;
        }
    }

    // 4. Inverse FFTs (overwrite rbuf_), 5. unpack with 1/(px*py).
    fftw_execute(plan_inv_.get());
    const double norm = 1.0 / static_cast<double>(rsz);
    #pragma omp parallel for schedule(static) if(N > 4096)
    for (Index idx = 0; idx < N; ++idx) {
        const Index i = idx % nx;
        const Index r = idx / nx;
        const Index j = r % ny;
        const Index k = r / ny;
        const std::size_t off = static_cast<std::size_t>(i + px * j);
        H_out[idx].x += rbuf_[static_cast<std::size_t>(0 * nz + k) * rsz + off] * norm;
        H_out[idx].y += rbuf_[static_cast<std::size_t>(1 * nz + k) * rsz + off] * norm;
        H_out[idx].z += rbuf_[static_cast<std::size_t>(2 * nz + k) * rsz + off] * norm;
    }
}

Real LayeredDemagField::energy(const VectorField3D& m, const Material& mat) const {
    const StructuredGrid& g = m.grid();
    VectorField3D H(g);
    H.set_uniform({0, 0, 0});
    accumulate(m, mat, H);
    Real E = 0;
    for (Index i = 0; i < m.size(); ++i) {
        const Real Ms = matf_ ? matf_->Ms(i) : mat.Ms;
        E -= constants::mu_0 * Ms * m[i].dot(H[i]) * g.cell_volume_at(i);
    }
    return 0.5 * E;
}

ScalarField3D LayeredDemagField::energy_density(const VectorField3D& m,
                                                const Material& mat) const {
    const StructuredGrid& g = m.grid();
    VectorField3D H(g);
    H.set_uniform({0, 0, 0});
    accumulate(m, mat, H);
    ScalarField3D e(g);
    for (Index i = 0; i < m.size(); ++i) {
        const Real Ms = matf_ ? matf_->Ms(i) : mat.Ms;
        e[i] = -0.5 * constants::mu_0 * Ms * m[i].dot(H[i]);
    }
    return e;
}

}  // namespace micromag
