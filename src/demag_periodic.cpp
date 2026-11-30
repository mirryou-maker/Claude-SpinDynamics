#include "micromag/demag_periodic.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <thread>

#include <fftw3.h>

#include "micromag/demag_tensor.hpp"
#include "micromag/types.hpp"
#include "micromag/material_field.hpp"

namespace micromag {

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

DemagFieldPeriodic::DemagFieldPeriodic(const StructuredGrid& grid, int n_rep)
    : nx_(grid.nx()), ny_(grid.ny()), nz_(grid.nz()),
      dx_(grid.dx()), dy_(grid.dy()), dz_(grid.require_uniform_z("DemagFieldPeriodic")),
      n_rep_(n_rep),
      far_field_rho_(demag_far_field_rho()),
      fft_nx_(nx_/2 + 1)
{
    const std::size_t real_size    = static_cast<std::size_t>(nx_*ny_*nz_);
    const std::size_t complex_size = static_cast<std::size_t>(fft_nx_*ny_*nz_);

    K_xx_.resize(complex_size); K_yy_.resize(complex_size); K_zz_.resize(complex_size);
    K_xy_.resize(complex_size); K_xz_.resize(complex_size); K_yz_.resize(complex_size);

    r_buf_.resize(real_size, 0.0);
    c_buf_.resize(complex_size);

    { static bool s_inited = false;
      if (!s_inited) { fftw_init_threads(); s_inited = true; }
      fftw_plan_with_nthreads(static_cast<int>(std::thread::hardware_concurrency())); }

    fftw_import_wisdom_from_filename("fftw_wisdom.dat");

    const unsigned flags = FFTW_MEASURE;
    plan_fwd_ = FFTWPlan(
        fftw_plan_dft_r2c_3d(
            static_cast<int>(nz_), static_cast<int>(ny_), static_cast<int>(nx_),
            r_buf_.data(),
            reinterpret_cast<fftw_complex*>(c_buf_.data()),
            flags));
    plan_inv_ = FFTWPlan(
        fftw_plan_dft_c2r_3d(
            static_cast<int>(nz_), static_cast<int>(ny_), static_cast<int>(nx_),
            reinterpret_cast<fftw_complex*>(c_buf_.data()),
            r_buf_.data(),
            flags));

    if (!plan_fwd_ || !plan_inv_)
        throw std::runtime_error("DemagFieldPeriodic: FFTW plan creation failed");

    fftw_export_wisdom_to_filename("fftw_wisdom.dat");

    precompute_kernel();
}

DemagFieldPeriodic::~DemagFieldPeriodic() {
    // plans are RAII (FFTWPlan)
}

// ---------------------------------------------------------------------------
// precompute_kernel
//
// For each kernel component K_αβ:
//   1. Fill r_buf_ with N_αβ^periodic(r) = Σ_n N_αβ^Newell(r + n·L)
//      using minimum-image convention for r and summing ±n_rep images.
//   2. Forward FFT → c_buf_ → store in K_αβ.
//   3. Zero the k=0 mode (K_αβ[0] = 0): uniform magnetisation has no demag
//      field in the periodic-BC convention.
// ---------------------------------------------------------------------------

void DemagFieldPeriodic::precompute_kernel() {
    // Image-sum tensor (shared with DemagFieldPeriodicGPU; demag_tensor.hpp):
    // exact Newell near, dipole quadrature for far images (rho_ff <= 0 → legacy).
    std::vector<DemagTensor6> T(static_cast<std::size_t>(nx_ * ny_ * nz_));
    periodic_kernel_real(static_cast<int>(nx_), static_cast<int>(ny_), static_cast<int>(nz_),
                         dx_, dy_, dz_, n_rep_, far_field_rho_, T.data());

    auto fill_k = [&](std::vector<std::complex<double>>& K_dest, double DemagTensor6::*comp) {
        for (std::size_t i = 0; i < T.size(); ++i) r_buf_[i] = T[i].*comp;
        fftw_execute(plan_fwd_.get());
        K_dest = c_buf_;
        K_dest[0] = 0.0;   // k=0: no demag field for uniform m (periodic convention)
    };
    fill_k(K_xx_, &DemagTensor6::xx);
    fill_k(K_yy_, &DemagTensor6::yy);
    fill_k(K_zz_, &DemagTensor6::zz);
    fill_k(K_xy_, &DemagTensor6::xy);
    fill_k(K_xz_, &DemagTensor6::xz);
    fill_k(K_yz_, &DemagTensor6::yz);
}

// ---------------------------------------------------------------------------
// accumulate — H_demag = -N·M, add to H_out
// ---------------------------------------------------------------------------

void DemagFieldPeriodic::accumulate(const VectorField3D& m,
                                     const Material& mat,
                                     VectorField3D& H_out) const {
    const double Ms      = mat.Ms;
    const std::size_t N  = static_cast<std::size_t>(nx_*ny_*nz_);
    const std::size_t Nc = static_cast<std::size_t>(fft_nx_*ny_*nz_);
    const double norm    = 1.0 / static_cast<double>(N);

    // Forward FFT of one magnetisation component
    std::vector<std::complex<double>> Mx_f(Nc), My_f(Nc), Mz_f(Nc);

    auto fft_comp = [&](int c, std::vector<std::complex<double>>& out) {
        #pragma omp parallel for schedule(static) if(N > 4096)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(N); ++i) {
            const Vec3& v = m[static_cast<Index>(i)];
            const double Ms_cell = matf_ ? matf_->Ms(static_cast<Index>(i)) : Ms;
            r_buf_[static_cast<std::size_t>(i)] = Ms_cell * (c == 0 ? v.x : c == 1 ? v.y : v.z);
        }
        fftw_execute(plan_fwd_.get());
        out = c_buf_;
    };

    fft_comp(0, Mx_f);
    fft_comp(1, My_f);
    fft_comp(2, Mz_f);

    // Inverse FFT of one output component and add to H_out
    auto ifft_add = [&](const std::vector<std::complex<double>>& Ka,
                         const std::vector<std::complex<double>>& Kb,
                         const std::vector<std::complex<double>>& Kc,
                         const std::vector<std::complex<double>>& Ma,
                         const std::vector<std::complex<double>>& Mb,
                         const std::vector<std::complex<double>>& Mc,
                         int out_comp) {
        #pragma omp parallel for schedule(static) if(Nc > 4096)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(Nc); ++i)
            c_buf_[static_cast<std::size_t>(i)] = Ka[i]*Ma[i] + Kb[i]*Mb[i] + Kc[i]*Mc[i];
        fftw_execute(plan_inv_.get());
        #pragma omp parallel for schedule(static) if(N > 4096)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(N); ++i) {
            const double h = -r_buf_[static_cast<std::size_t>(i)] * norm;
            Vec3& hv = H_out[static_cast<Index>(i)];
            if      (out_comp == 0) hv.x += h;
            else if (out_comp == 1) hv.y += h;
            else                    hv.z += h;
        }
    };

    ifft_add(K_xx_, K_xy_, K_xz_, Mx_f, My_f, Mz_f, 0);  // Hx
    ifft_add(K_xy_, K_yy_, K_yz_, Mx_f, My_f, Mz_f, 1);  // Hy
    ifft_add(K_xz_, K_yz_, K_zz_, Mx_f, My_f, Mz_f, 2);  // Hz
}

// ---------------------------------------------------------------------------
// energy  E = -μ₀/2 · Ms · Σ m·H_demag · dV
// ---------------------------------------------------------------------------

Real DemagFieldPeriodic::energy(const VectorField3D& m,
                                 const Material& mat) const {
    VectorField3D H(m.grid());
    for (Index i = 0; i < H.size(); ++i) H[i] = {0,0,0};
    accumulate(m, mat, H);

    Real E = 0.0;
    const Real dV = m.grid().cell_volume();
    for (Index i = 0; i < m.size(); ++i) {
        const Real Ms_cell = matf_ ? matf_->Ms(i) : mat.Ms;
        E -= constants::mu_0 * Ms_cell * m[i].dot(H[i]) * dV;
    }
    return 0.5*E;
}

}  // namespace micromag
