#pragma once

#include <vector>

#include "types.hpp"

namespace micromag {

// Cell-centered Cartesian grid, uniform in-plane (dx, dy).
//
// Uniform grid (the classic constructor): every layer has thickness dz and
// cell (i,j,k) occupies [i*dx, (i+1)*dx] x [j*dy, (j+1)*dy] x [k*dz, (k+1)*dz].
//
// Layered grid ("Method A", per-layer thickness t_k along z): built with the
// StructuredGrid(nx, ny, dx, dy, dz_layers) constructor. Layer k occupies
// [z_lower(k), z_lower(k) + dz(k)] with z_lower(0) = 0. If every supplied
// thickness is identical the grid is reported as uniform (is_uniform_z()) and
// behaves exactly like the classic constructor with that dz.
//
// On a NON-uniform grid the scalar accessors dz() and cell_volume() throw
// std::logic_error: there is no single cell thickness, and every code path that
// has not been audited for non-uniform z must fail loudly rather than silently
// use a wrong value. Use dz(k), cell_volume_layer(k) or cell_volume_at(idx).
class StructuredGrid {
public:
    StructuredGrid(Index nx, Index ny, Index nz, Real dx, Real dy, Real dz);

    // Per-layer thickness constructor: nz = dz_layers.size() (>= 1), every
    // entry > 0. Throws std::invalid_argument otherwise.
    StructuredGrid(Index nx, Index ny, Real dx, Real dy,
                   std::vector<Real> dz_layers);

    Index nx() const { return nx_; }
    Index ny() const { return ny_; }
    Index nz() const { return nz_; }

    Real dx() const { return dx_; }
    Real dy() const { return dy_; }

    // Uniform cell thickness. Throws std::logic_error on a non-uniform grid.
    Real dz() const {
        if (!uniform_z_) throw_nonuniform("dz()");
        return dz_;
    }

    // True when every layer has the same thickness.
    bool is_uniform_z() const { return uniform_z_; }

    // Thickness of layer k [m] (valid for uniform and layered grids).
    Real dz(Index k) const {
        return uniform_z_ ? dz_ : dz_layers_[static_cast<std::size_t>(k)];
    }

    // Lower z boundary of layer k [m]; z_lower(nz) is the total thickness.
    Real z_lower(Index k) const {
        return uniform_z_ ? static_cast<Real>(k) * dz_
                          : z_edges_[static_cast<std::size_t>(k)];
    }

    // All layer thicknesses (length nz; filled for uniform grids too).
    std::vector<Real> dz_layers() const;

    Index size() const { return nx_ * ny_ * nz_; }

    // Uniform cell volume. Throws std::logic_error on a non-uniform grid.
    Real cell_volume() const {
        if (!uniform_z_) throw_nonuniform("cell_volume()");
        return dx_ * dy_ * dz_;
    }

    // Volume of a cell in layer k [m^3].
    Real cell_volume_layer(Index k) const { return dx_ * dy_ * dz(k); }

    // Volume of the cell with linear index idx [m^3]. For a uniform grid this
    // is bitwise identical to cell_volume().
    Real cell_volume_at(Index idx) const {
        return uniform_z_ ? dx_ * dy_ * dz_
                          : dx_ * dy_ * dz_layers_[static_cast<std::size_t>(idx / (nx_ * ny_))];
    }

    // Total volume of the grid [m^3].
    Real total_volume() const {
        return static_cast<Real>(nx_ * ny_) * dx_ * dy_ * extent().z;
    }

    // x is fastest (i varies first), matches numpy/Fortran convention.
    Index linear_index(Index i, Index j, Index k) const {
        return i + nx_ * (j + ny_ * k);
    }

    Vec3 cell_center(Index i, Index j, Index k) const {
        if (uniform_z_)
            return {(static_cast<Real>(i) + Real{0.5}) * dx_,
                    (static_cast<Real>(j) + Real{0.5}) * dy_,
                    (static_cast<Real>(k) + Real{0.5}) * dz_};
        const std::size_t kk = static_cast<std::size_t>(k);
        return {(static_cast<Real>(i) + Real{0.5}) * dx_,
                (static_cast<Real>(j) + Real{0.5}) * dy_,
                z_edges_[kk] + Real{0.5} * dz_layers_[kk]};
    }

    Vec3 extent() const {
        return {static_cast<Real>(nx_) * dx_,
                static_cast<Real>(ny_) * dy_,
                uniform_z_ ? static_cast<Real>(nz_) * dz_ : z_edges_.back()};
    }

    // Returns dz() on a uniform grid; on a non-uniform grid throws
    // std::invalid_argument("<who>: non-uniform layer thickness ... not
    // supported"). For constructors / entry points of features that have not
    // (yet) been generalised to per-layer thickness.
    Real require_uniform_z(const char* who) const;

private:
    Index nx_, ny_, nz_;
    Real dx_, dy_, dz_;
    bool uniform_z_ = true;
    std::vector<Real> dz_layers_;   // non-uniform only: thickness per layer (nz)
    std::vector<Real> z_edges_;     // non-uniform only: layer boundaries (nz+1)

    [[noreturn]] static void throw_nonuniform(const char* what);
};

}  // namespace micromag
