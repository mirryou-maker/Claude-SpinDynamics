#include "micromag/grid.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace micromag {

StructuredGrid::StructuredGrid(Index nx, Index ny, Index nz,
                               Real dx, Real dy, Real dz)
    : nx_(nx), ny_(ny), nz_(nz), dx_(dx), dy_(dy), dz_(dz) {
    if (nx <= 0 || ny <= 0 || nz <= 0) {
        throw std::invalid_argument("Grid dimensions must be positive");
    }
    if (dx <= 0 || dy <= 0 || dz <= 0) {
        throw std::invalid_argument("Cell sizes must be positive");
    }
}

StructuredGrid::StructuredGrid(Index nx, Index ny, Real dx, Real dy,
                               std::vector<Real> dz_layers)
    : nx_(nx), ny_(ny), nz_(static_cast<Index>(dz_layers.size())),
      dx_(dx), dy_(dy), dz_(0) {
    if (nx <= 0 || ny <= 0 || dz_layers.empty()) {
        throw std::invalid_argument(
            "Grid dimensions must be positive (layered grid needs >= 1 layer)");
    }
    if (dx <= 0 || dy <= 0) {
        throw std::invalid_argument("Cell sizes must be positive");
    }
    for (Real t : dz_layers) {
        // !(t > 0) also rejects NaN.
        if (!(t > 0)) throw std::invalid_argument("Layer thicknesses must be positive");
    }
    bool all_equal = true;
    for (Real t : dz_layers) all_equal = all_equal && (t == dz_layers.front());
    if (all_equal) {
        // Identical layers: exactly the classic uniform grid.
        dz_ = dz_layers.front();
        uniform_z_ = true;
        return;
    }
    uniform_z_ = false;
    z_edges_.resize(dz_layers.size() + 1);
    z_edges_[0] = 0;
    for (std::size_t k = 0; k < dz_layers.size(); ++k)
        z_edges_[k + 1] = z_edges_[k] + dz_layers[k];
    dz_layers_ = std::move(dz_layers);
}

std::vector<Real> StructuredGrid::dz_layers() const {
    if (uniform_z_) return std::vector<Real>(static_cast<std::size_t>(nz_), dz_);
    return dz_layers_;
}

Real StructuredGrid::require_uniform_z(const char* who) const {
    if (!uniform_z_) {
        throw std::invalid_argument(
            std::string(who) +
            ": non-uniform layer thickness (z) is not supported by this feature; "
            "use a uniform StructuredGrid(nx, ny, nz, dx, dy, dz)");
    }
    return dz_;
}

void StructuredGrid::throw_nonuniform(const char* what) {
    throw std::logic_error(
        std::string("StructuredGrid::") + what +
        " called on a grid with non-uniform layer thickness; use the per-layer "
        "accessors dz(k) / cell_volume_layer(k) / cell_volume_at(idx)");
}

}  // namespace micromag
