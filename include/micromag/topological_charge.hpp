#pragma once

#include "field.hpp"
#include "grid.hpp"
#include "types.hpp"

namespace micromag {

// Topological charge (skyrmion number) for 2D spin textures.
//
// q_cell = m · (∂m/∂x × ∂m/∂y)   (discrete central differences, Neumann BC)
// Q      = (1/4π) Σ_cells q_cell * dx*dy
//
// For a uniform film (nz layers): Q is summed over all z-layers.
// Perfect Néel/Bloch skyrmion → Q ≈ ±1 (for nz=1).
//
// Returns: {total_Q, per-cell density field}
// density[i] = q_cell (without 1/4π or dA — raw lattice density)
// so that Q = (dx*dy / 4π) * Σ density[i].
std::pair<Real, ScalarField3D>
topological_charge(const VectorField3D& m);

// Convenience: return only total Q.
Real topological_charge_Q(const VectorField3D& m);

// Return only the per-cell density field q(ix,iy,iz) = m·(dm_dx × dm_dy).
ScalarField3D topological_charge_density(const VectorField3D& m);

// mumax3-compatible estimator: the stencil of mumax3 ext_topologicalcharge
// (cuda/topologicalcharge.cu): 4th-order 5-point central difference in the
// interior, falling back to 2nd/1st-order one-sided or central differences
// where a neighbour within two cells is outside the grid or has |m| = 0
// (vacuum); cells with |m| = 0 contribute nothing. Open boundaries (no PBC).
// Q = dx·dy/(4π·nz) · Σ q (mumax3 averages over z-layers). Use this when
// comparing Q with mumax3; the default estimator above is 2nd-order and
// differs by O(dx²) for sharp textures (e.g. 0.07 for a ~10 nm skyrmion on
// 2 nm cells).
Real topological_charge_Q_mumax3(const VectorField3D& m);
ScalarField3D topological_charge_density_mumax3(const VectorField3D& m);

}  // namespace micromag
