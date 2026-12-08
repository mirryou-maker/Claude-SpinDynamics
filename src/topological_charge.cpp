#include "micromag/topological_charge.hpp"
#include "micromag/detail/grad_helpers.hpp"
#include <numbers>

namespace micromag {

namespace {
// Compute q(ix,iy,iz) = m · (dm_dx × dm_dy) using central differences (Neumann BC).
inline Real q_cell(const VectorField3D& m, const StructuredGrid& g,
                   Index ix, Index iy, Index iz) {
    const Vec3 gx = detail::grad_x(m, g, ix, iy, iz);
    const Vec3 gy = detail::grad_y(m, g, ix, iy, iz);
    return m[g.linear_index(ix, iy, iz)].dot(gx.cross(gy));
}
}  // anonymous namespace

ScalarField3D topological_charge_density(const VectorField3D& m) {
    const StructuredGrid& g = m.grid();
    ScalarField3D dens(g);
    for (Index iz = 0; iz < g.nz(); ++iz)
    for (Index iy = 0; iy < g.ny(); ++iy)
    for (Index ix = 0; ix < g.nx(); ++ix)
        dens[g.linear_index(ix, iy, iz)] = q_cell(m, g, ix, iy, iz);
    return dens;
}

std::pair<Real, ScalarField3D> topological_charge(const VectorField3D& m) {
    const StructuredGrid& g = m.grid();
    ScalarField3D dens = topological_charge_density(m);
    const Real factor = g.dx() * g.dy() / (4.0 * std::numbers::pi);
    Real Q = 0.0;
    for (Index i = 0; i < dens.size(); ++i)
        Q += dens[i];
    return {Q * factor, dens};
}

Real topological_charge_Q(const VectorField3D& m) {
    return topological_charge(m).first;
}

namespace {
inline bool is0(const Vec3& v) { return v.x == 0.0 && v.y == 0.0 && v.z == 0.0; }

// One derivative along an axis with mumax3's stencil selection
// (cuda/topologicalcharge.cu). mm2..mp2 = neighbours at -2..+2 (zero if
// outside the grid). Not divided by the cell size (mumax3 applies 1/(cx·cy)).
inline Vec3 d_mumax3(const Vec3& m0, const Vec3& mm2, const Vec3& mm1,
                     const Vec3& mp1, const Vec3& mp2) {
    if (is0(mp1) && is0(mm1))                          return Vec3(0, 0, 0);
    if ((is0(mm2) || is0(mp2)) && !is0(mp1) && !is0(mm1)) return 0.5 * (mp1 - mm1);
    if (is0(mp1) && is0(mm2))                          return m0 - mm1;
    if (is0(mm1) && is0(mp2))                          return mp1 - m0;
    if (!is0(mm2) && is0(mp1))                         return 0.5 * mm2 - 2.0 * mm1 + 1.5 * m0;
    if (!is0(mp2) && is0(mm1))                         return -0.5 * mp2 + 2.0 * mp1 - 1.5 * m0;
    return (2.0 / 3.0) * (mp1 - mm1) + (1.0 / 12.0) * (mm2 - mp2);
}
}  // anonymous namespace

ScalarField3D topological_charge_density_mumax3(const VectorField3D& m) {
    const StructuredGrid& g = m.grid();
    ScalarField3D dens(g);
    const Index nx = g.nx(), ny = g.ny(), nz = g.nz();
    auto at = [&](Index ix, Index iy, Index iz) -> Vec3 {
        if (ix < 0 || ix >= nx || iy < 0 || iy >= ny) return Vec3(0, 0, 0);
        return m[g.linear_index(ix, iy, iz)];
    };
    for (Index iz = 0; iz < nz; ++iz)
    for (Index iy = 0; iy < ny; ++iy)
    for (Index ix = 0; ix < nx; ++ix) {
        const Vec3 m0 = at(ix, iy, iz);
        Real q = 0.0;
        if (!is0(m0)) {
            const Vec3 dx = d_mumax3(m0, at(ix - 2, iy, iz), at(ix - 1, iy, iz),
                                     at(ix + 1, iy, iz), at(ix + 2, iy, iz));
            const Vec3 dy = d_mumax3(m0, at(ix, iy - 2, iz), at(ix, iy - 1, iz),
                                     at(ix, iy + 1, iz), at(ix, iy + 2, iz));
            q = m0.dot(dx.cross(dy));
        }
        dens[g.linear_index(ix, iy, iz)] = q;   // per-cell, dimensionless (no 1/(dx·dy))
    }
    return dens;
}

Real topological_charge_Q_mumax3(const VectorField3D& m) {
    const ScalarField3D dens = topological_charge_density_mumax3(m);
    Real s = 0.0;
    for (Index i = 0; i < dens.size(); ++i) s += dens[i];
    return s / (4.0 * std::numbers::pi * static_cast<Real>(m.grid().nz()));
}

}  // namespace micromag
