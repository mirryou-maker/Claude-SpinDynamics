#pragma once

// Layered open-BC demagnetisation ("Method A"): grid uniform in-plane
// (dx, dy) with a per-layer thickness t_k along z.
//
//   H_k(r) = - sum_l  N^{kl}(r - r') . M_l(r')
//
// N^{kl} is the exact Newell (1993) cell-pair tensor generalised to unequal
// source/target boxes: the 64-term alternating sum of src/demag.cpp with the
// z arguments replaced by differences of layer boundaries,
//   z(ic, ig) = z_edge[k + ic] - z_edge[l + ig],
// normalised by 1/(4 pi dx dy t_k) (target volume). Far pairs (centre distance
// >= far_field_rho * max box dimension) use a Gauss–Legendre quadrature of the
// point-dipole kernel over the two boxes (box-overlap reduced to 1-D trapezoid
// weights per axis) instead, because the 64-term sum loses all significant
// digits to cancellation at large distances (see docs/design/layered_z_demag.md).
//
// Algorithm: in-plane zero-padded 2-D FFT (2nx x 2ny), dense layer-pair sum in
// Fourier space. Reciprocity t_k N^{kl}(r) = t_l N^{lk}(-r) is used so only the
// nz(nz+1)/2 pairs k <= l are stored. Per pair, the Fourier transforms of
// N_xx, N_yy, N_zz, N_xy are real and those of N_xz, N_yz purely imaginary, so
// each component is stored as one real array.

#include <complex>
#include <cstddef>
#include <vector>

#include "effective_field.hpp"
#include "field.hpp"
#include "fftw_plan_handle.hpp"
#include "grid.hpp"
#include "material.hpp"
#include "demag_tensor.hpp"
#include "types.hpp"

namespace micromag {

class MaterialField3D;

struct LayeredDemagOptions {
    // Pairs whose centre distance / max(dx, dy, t_target, t_source) is >= this
    // value use the far-field quadrature. <= 0 disables the switch (pure
    // Newell). Defaults to the global demag_far_field_rho() (8 unless changed
    // via set_demag_far_field_rho / MICROMAG_DEMAG_FAR_FIELD_RHO).
    double far_field_rho = demag_far_field_rho();
};

// Exact Newell tensor between a target box [0,dx]x[0,dy]x[zt0,zt1] and a
// source box translated in-plane by (-X, -Y): i.e. X = ix*dx, Y = iy*dy is the
// target-minus-source lower-corner offset; source spans [zs0,zs1].
DemagTensor6 layered_pair_tensor_newell(int ix, int iy, double dx, double dy,
                                        double zt0, double zt1,
                                        double zs0, double zs1);

// Gauss–Legendre (n points per trapezoid segment) quadrature of the
// point-dipole kernel over the same two boxes. Accurate far from the source.
DemagTensor6 layered_pair_tensor_quadrature(int ix, int iy, double dx, double dy,
                                            double zt0, double zt1,
                                            double zs0, double zs1, int n);

// Production choice (Newell near, quadrature far) used by the kernel builder.
DemagTensor6 layered_pair_tensor(int ix, int iy, double dx, double dy,
                                 double zt0, double zt1,
                                 double zs0, double zs1,
                                 const LayeredDemagOptions& opt);

// Fourier-space layered kernel shared by the CPU and GPU implementations.
struct LayeredDemagKernel {
    Index nx = 0, ny = 0, nz = 0;
    Index px = 0, py = 0;          // padded in-plane FFT size (2nx, 2ny)
    Index fft_nx = 0;              // px/2 + 1 (r2c output)
    std::size_t csz = 0;           // py * fft_nx
    std::vector<double> t;         // layer thicknesses (nz)
    // data[(pair*6 + comp)*csz + q], comp = xx,yy,zz,xy (real part),
    // xz,yz (imaginary part). pair = pair_index(k, l), k <= l.
    std::vector<double> data;

    std::size_t n_pairs() const {
        return static_cast<std::size_t>(nz * (nz + 1) / 2);
    }
    std::size_t pair_index(Index k, Index l) const {   // requires k <= l
        return static_cast<std::size_t>(k * nz - (k * (k - 1)) / 2 + (l - k));
    }
};

LayeredDemagKernel build_layered_demag_kernel(const StructuredGrid& grid,
                                              const LayeredDemagOptions& opt = {});

// ---------------------------------------------------------------------------
// LayeredDemagField — CPU implementation (FFTW). Works on uniform and
// non-uniform grids; DemagField delegates to it when the grid is layered.
// ---------------------------------------------------------------------------
class LayeredDemagField : public IEffectiveField {
public:
    explicit LayeredDemagField(const StructuredGrid& grid,
                               const LayeredDemagOptions& opt = {});
    ~LayeredDemagField() override;

    LayeredDemagField(const LayeredDemagField&)            = delete;
    LayeredDemagField& operator=(const LayeredDemagField&) = delete;

    void accumulate(const VectorField3D& m, const Material& mat,
                    VectorField3D& H_out) const override;
    Real energy(const VectorField3D& m, const Material& mat) const override;
    ScalarField3D energy_density(const VectorField3D& m,
                                  const Material& mat) const override;
    const char* name() const override { return "LayeredDemagField"; }

    void set_material_field(const MaterialField3D* matf) { matf_ = matf; }
    void clear_material_field() { matf_ = nullptr; }
    const MaterialField3D* material_field() const { return matf_; }

    // Same as accumulate() but with an explicit per-cell Ms source (used by
    // DemagField's delegation so its own set_material_field keeps working).
    void accumulate_ms(const VectorField3D& m, double Ms_uniform,
                       const MaterialField3D* matf, VectorField3D& H_out) const;

    const LayeredDemagKernel& kernel() const { return K_; }

private:
    const MaterialField3D* matf_{nullptr};
    LayeredDemagKernel K_;
    std::size_t rsz_ = 0;                       // px*py
    mutable std::vector<double> rbuf_;          // [3*nz][py][px]
    mutable std::vector<std::complex<double>> mf_;   // [3*nz][csz] FFT(M)
    mutable std::vector<std::complex<double>> hf_;   // [3*nz][csz] H_f
    FFTWPlan plan_fwd_;
    FFTWPlan plan_inv_;
};

}  // namespace micromag
