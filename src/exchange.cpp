#include "micromag/exchange.hpp"
#include "micromag/geom_mask.hpp"
#include "micromag/material_field.hpp"
#include "micromag/region_map.hpp"
#include "micromag/detail/grad_helpers.hpp"

#include <vector>

namespace micromag {

namespace {

// Linear index of the neighbor to use for the bond from (i,j,k) in direction
// (di,dj,dk), with Neumann fallback for both grid AND mask boundaries.
// If mask != nullptr and the in-bounds neighbor has mask < 0.5, the centre
// index is returned (zero exchange flux at the geometry interface).
inline Index neighbor_index(const StructuredGrid& g,
                            Index i, Index j, Index k,
                            Index di, Index dj, Index dk,
                            BoundaryCondition bc,
                            const GeomMask* mask) {
    Index ni = i + di, nj = j + dj, nk = k + dk;
    const bool out = (ni < 0 || ni >= g.nx() ||
                      nj < 0 || nj >= g.ny() ||
                      nk < 0 || nk >= g.nz());
    if (!out) {
        if (mask && (*mask)(ni, nj, nk) < Real{0.5})
            return g.linear_index(i, j, k);
        return g.linear_index(ni, nj, nk);
    }
    if (bc == BoundaryCondition::Neumann) return g.linear_index(i, j, k);
    // Periodic — sign-safe modulo
    ni = (ni % g.nx() + g.nx()) % g.nx();
    nj = (nj % g.ny() + g.ny()) % g.ny();
    nk = (nk % g.nz() + g.nz()) % g.nz();
    return g.linear_index(ni, nj, nk);
}

// Region-boundary exchange stiffness (harmonic mean — Oxs/mumax3 convention).
inline Real harmonic_mean(Real a, Real b) {
    const Real s = a + b;
    return (s > 0) ? (Real{2} * a * b / s) : Real{0};
}

// Non-uniform layer thickness: energy-consistent flux form of the z part of
// the Laplacian,
//   (lap m)_z,k = [ (m_{k+1}-m_k)/h_{k+1/2} - (m_k-m_{k-1})/h_{k-1/2} ] / t_k,
//   h_{k+-1/2} = (t_k + t_{k+-1}) / 2,
// i.e. per-layer bond coefficients czp[k] = 1/(t_k h_{k+1/2}) (bond to k+1)
// and czm[k] = 1/(t_k h_{k-1/2}) (bond to k-1). Periodic BC wraps the
// spacing between layers nz-1 and 0; Neumann edges never use the outer
// coefficient (the neighbour is the cell itself, zero flux).
inline Real half_sum(Real a, Real b) { return Real{0.5} * (a + b); }

void layered_z_coeffs(const StructuredGrid& g, std::vector<Real>& czp,
                      std::vector<Real>& czm) {
    const Index nz = g.nz();
    czp.assign(static_cast<std::size_t>(nz), Real{0});
    czm.assign(static_cast<std::size_t>(nz), Real{0});
    for (Index k = 0; k < nz; ++k) {
        const Real tk = g.dz(k);
        const Index kp = (k + 1 < nz) ? k + 1 : 0;      // periodic wrap
        const Index km = (k > 0) ? k - 1 : nz - 1;
        czp[static_cast<std::size_t>(k)] = Real{1} / (tk * half_sum(tk, g.dz(kp)));
        czm[static_cast<std::size_t>(k)] = Real{1} / (tk * half_sum(tk, g.dz(km)));
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// set_inter_exchange / inter_exchange / clear_inter_exchange
// ---------------------------------------------------------------------------
void ExchangeField::set_inter_exchange(uint8_t ri, uint8_t rj, Real A_IEC) {
    inter_A_[inter_key(ri, rj)] = A_IEC;
}

Real ExchangeField::inter_exchange(uint8_t ri, uint8_t rj) const {
    auto it = inter_A_.find(inter_key(ri, rj));
    return (it != inter_A_.end()) ? it->second : Real{-1};
}

// ---------------------------------------------------------------------------
// accumulate
// ---------------------------------------------------------------------------
void ExchangeField::accumulate(const VectorField3D& m,
                                const Material& mat,
                                VectorField3D& H_out) const {
    if (!matf_ && mat.A_exchange == 0 && !rmap_) return;

    const StructuredGrid& g = m.grid();
    const Real idx2 = 1.0 / (g.dx() * g.dx());
    const Real idy2 = 1.0 / (g.dy() * g.dy());
    const bool uz   = g.is_uniform_z();
    const Real idz2 = uz ? 1.0 / (g.dz() * g.dz()) : Real{0};
    std::vector<Real> czp, czm;           // layered grids: per-layer z bond coefficients
    if (!uz) layered_z_coeffs(g, czp, czm);
    const Real pre_uniform = 2.0 * mat.A_exchange / (constants::mu_0 * mat.Ms);

    // Flattened single loop (x-fastest: ic = i + nx*(j + ny*k)) so OpenMP
    // parallelises across all cells regardless of thin-z grid shape. Each
    // iteration writes only its own H_out[ic] → race-free.
    const Index nx = g.nx(), ny = g.ny(), nz = g.nz();
    const Index Ntot = nx * ny * nz;
    #pragma omp parallel for schedule(static) if(Ntot > 4096)
    for (Index ic = 0; ic < Ntot; ++ic) {
        const Index i    = ic % nx;
        const Index trow = ic / nx;
        const Index j    = trow % ny;
        const Index k    = trow / ny;
        // Skip cells outside the geometry (mask == 0 → inactive)
        if (mask_ && (*mask_)(i, j, k) < Real{0.5}) continue;

        const Vec3  mc = m[ic];
        // z bond coefficients (uniform: both = 1/dz^2, bitwise as before).
        const Real cpz = uz ? idz2 : czp[static_cast<std::size_t>(k)];
        const Real cmz = uz ? idz2 : czm[static_cast<std::size_t>(k)];

        const Index in_px = neighbor_index(g, i,j,k, +1,0,0, bc_, mask_);
        const Index in_mx = neighbor_index(g, i,j,k, -1,0,0, bc_, mask_);
        const Index in_py = neighbor_index(g, i,j,k, 0,+1,0, bc_, mask_);
        const Index in_my = neighbor_index(g, i,j,k, 0,-1,0, bc_, mask_);
        const Index in_pz = neighbor_index(g, i,j,k, 0,0,+1, bc_, mask_);
        const Index in_mz = neighbor_index(g, i,j,k, 0,0,-1, bc_, mask_);

        const bool need_per_bond = (matf_ != nullptr) || (rmap_ != nullptr && !inter_A_.empty());

        if (!need_per_bond) {
            Vec3 lap = (m[in_px] - mc) * idx2 + (m[in_mx] - mc) * idx2 +
                       (m[in_py] - mc) * idy2 + (m[in_my] - mc) * idy2 +
                       (m[in_pz] - mc) * cpz + (m[in_mz] - mc) * cmz;
            H_out[ic] += lap * pre_uniform;
            continue;
        }

        // Per-bond path: per-cell material or inter-region coupling
        const Real Ms_c = matf_ ? matf_->Ms(ic) : mat.Ms;
        if (Ms_c <= 0) continue;
        const Real A_c   = matf_ ? matf_->A_exchange(ic) : mat.A_exchange;
        const Real pre_c = 2.0 / (constants::mu_0 * Ms_c);

        // Returns A_ij for the bond (ic → in), respecting inter-region table.
        const uint8_t rid_c = rmap_ ? (*rmap_)[ic] : uint8_t{0};
        auto bond_A = [&](Index in) -> Real {
            // mumax3 convention (Aex·sign(Msat)): no exchange into a
            // nonmagnetic (Ms = 0) neighbour.
            if (matf_ && matf_->Ms(in) <= 0) return Real{0};
            if (rmap_) {
                uint8_t rid_n = (*rmap_)[in];
                if (rid_n != rid_c) {
                    Real iec = lookup_inter(rid_c, rid_n);
                    if (!std::isnan(iec)) return iec;
                }
            }
            const Real A_n = matf_ ? matf_->A_exchange(in) : mat.A_exchange;
            return harmonic_mean(A_c, A_n);
        };

        auto bond = [&](Index in, Real ih2) -> Vec3 {
            return (m[in] - mc) * (bond_A(in) * ih2);
        };

        Vec3 acc = bond(in_px, idx2) + bond(in_mx, idx2)
                 + bond(in_py, idy2) + bond(in_my, idy2)
                 + bond(in_pz, cpz) + bond(in_mz, cmz);
        H_out[ic] += acc * pre_c;
    }
}

Real ExchangeField::energy(const VectorField3D& m,
                            const Material& mat) const {
    // Guard mirrors accumulate(): a region map with an inter-region table can
    // drive coupling even when uniform A and matf are absent.
    if (!matf_ && mat.A_exchange == 0 && !rmap_) return 0;

    const StructuredGrid& g = m.grid();
    // Uniform grid: sum A|dm|^2/d^2 over bonds, times the cell volume (as before).
    // Layered grid: each bond carries its own volume -- in-plane bonds of layer
    // k weigh V_k = dx dy t_k, z bonds between k and k+1 weigh dx dy h_{k+1/2}
    // (energy-consistent with the flux-form field), so the per-bond weights
    // absorb the volume and the final factor is 1.
    const bool uz   = g.is_uniform_z();
    const Real V    = uz ? g.cell_volume() : Real{1};
    const Real idx2 = 1.0 / (g.dx() * g.dx());
    const Real idy2 = 1.0 / (g.dy() * g.dy());
    const Real idz2 = uz ? 1.0 / (g.dz() * g.dz()) : Real{0};
    const Real dxdy = g.dx() * g.dy();
    Real sum = 0;

    // Iterate only +x, +y, +z bonds to avoid double-counting.
    // Skip bonds where either endpoint is outside the geometry.
    for (Index k = 0; k < g.nz(); ++k)
    for (Index j = 0; j < g.ny(); ++j)
    for (Index i = 0; i < g.nx(); ++i) {
        if (mask_ && (*mask_)(i, j, k) < Real{0.5}) continue;

        const Index ic = g.linear_index(i, j, k);
        const Vec3  mc = m[ic];
        const Real  A_c = matf_ ? matf_->A_exchange(ic) : mat.A_exchange;
        const uint8_t rid_c = rmap_ ? (*rmap_)[ic] : uint8_t{0};
        const Real wx = uz ? idx2 : idx2 * g.cell_volume_layer(k);
        const Real wy = uz ? idy2 : idy2 * g.cell_volume_layer(k);
        const Index kp = (k + 1 < g.nz()) ? k + 1 : 0;
        const Real wz = uz ? idz2 : dxdy / half_sum(g.dz(k), g.dz(kp));

        auto add_bond = [&](Index ni, Index nj, Index nk, Real ih2) {
            if (mask_ && (*mask_)(ni, nj, nk) < Real{0.5}) return;
            const Index in = g.linear_index(ni, nj, nk);
            // Same bond coupling as accumulate(): no bond to an Ms = 0 cell,
            // then inter-region table, per-cell harmonic mean, uniform A.
            if (matf_ && (matf_->Ms(in) <= 0 || matf_->Ms(ic) <= 0)) return;
            Real A_b;
            if (rmap_ && (*rmap_)[in] != rid_c &&
                !std::isnan(lookup_inter(rid_c, (*rmap_)[in]))) {
                A_b = lookup_inter(rid_c, (*rmap_)[in]);
            } else {
                A_b = matf_ ? harmonic_mean(A_c, matf_->A_exchange(in)) : A_c;
            }
            Vec3 d = m[in] - mc;
            sum += A_b * d.norm_squared() * ih2;
        };

        if (i + 1 < g.nx())                              add_bond(i+1, j,   k,   wx);
        else if (bc_ == BoundaryCondition::Periodic)      add_bond(0,   j,   k,   wx);

        if (j + 1 < g.ny())                              add_bond(i,   j+1, k,   wy);
        else if (bc_ == BoundaryCondition::Periodic)      add_bond(i,   0,   k,   wy);

        if (k + 1 < g.nz())                              add_bond(i,   j,   k+1, wz);
        else if (bc_ == BoundaryCondition::Periodic)      add_bond(i,   j,   0,   wz);
    }
    return sum * V;
}

ScalarField3D ExchangeField::energy_density(const VectorField3D& m,
                                             const Material& mat) const {
    ScalarField3D edens(m.grid());
    if (!matf_ && mat.A_exchange == 0 && !rmap_) return edens;

    const StructuredGrid& g = m.grid();

    if ((rmap_ && !inter_A_.empty()) || !g.is_uniform_z() || matf_) {
        // Inter-region couplings modify individual BONDS, which a cell-wise
        // gradient formula cannot represent. Use the bond half-sum instead
        // (each bond's energy split between its endpoints); consistent with
        // energy() and accumulate().
        // Also used for layered (non-uniform z) grids: a z half-bond of cell k
        // towards k+-1 carries 0.5 A |dm|^2 / (t_k h_{k+-1/2}), so that
        // sum_i e_i V_i equals energy() (for Neumann BC).
        const bool uz   = g.is_uniform_z();
        const Real idx2 = 1.0 / (g.dx() * g.dx());
        const Real idy2 = 1.0 / (g.dy() * g.dy());
        const Real idz2 = uz ? 1.0 / (g.dz() * g.dz()) : Real{0};
        auto zc = [&](Index iz, Index nk) -> Real {
            return uz ? idz2 : Real{1} / (g.dz(iz) * half_sum(g.dz(iz), g.dz(nk)));
        };
        for (Index iz = 0; iz < g.nz(); ++iz)
        for (Index iy = 0; iy < g.ny(); ++iy)
        for (Index ix = 0; ix < g.nx(); ++ix) {
            if (mask_ && (*mask_)(ix, iy, iz) < Real{0.5}) continue;
            const Index ic = g.linear_index(ix, iy, iz);
            const Vec3  mc = m[ic];
            const Real  A_c = matf_ ? matf_->A_exchange(ic) : mat.A_exchange;
            const uint8_t rid_c = rmap_ ? (*rmap_)[ic] : uint8_t{0};
            Real e = 0;
            auto half_bond = [&](Index ni, Index nj, Index nk, Real ih2) {
                if (ni < 0 || ni >= g.nx() || nj < 0 || nj >= g.ny() ||
                    nk < 0 || nk >= g.nz()) return;
                if (mask_ && (*mask_)(ni, nj, nk) < Real{0.5}) return;
                const Index in = g.linear_index(ni, nj, nk);
                if (matf_ && (matf_->Ms(in) <= 0 || matf_->Ms(ic) <= 0)) return;
                Real A_b;
                if (rmap_ && (*rmap_)[in] != rid_c &&
                    !std::isnan(lookup_inter(rid_c, (*rmap_)[in]))) {
                    A_b = lookup_inter(rid_c, (*rmap_)[in]);
                } else {
                    A_b = matf_ ? harmonic_mean(A_c, matf_->A_exchange(in)) : A_c;
                }
                Vec3 d = m[in] - mc;
                e += Real{0.5} * A_b * d.norm_squared() * ih2;
            };
            half_bond(ix-1, iy, iz, idx2); half_bond(ix+1, iy, iz, idx2);
            half_bond(ix, iy-1, iz, idy2); half_bond(ix, iy+1, iz, idy2);
            if (iz > 0)          half_bond(ix, iy, iz-1, zc(iz, iz-1));
            if (iz + 1 < g.nz()) half_bond(ix, iy, iz+1, zc(iz, iz+1));
            edens[ic] = e;
        }
        return edens;
    }

    for (Index iz = 0; iz < g.nz(); ++iz)
    for (Index iy = 0; iy < g.ny(); ++iy)
    for (Index ix = 0; ix < g.nx(); ++ix) {
        if (mask_ && (*mask_)(ix, iy, iz) < Real{0.5}) continue;
        const Index idx = g.linear_index(ix, iy, iz);
        const Real A = matf_ ? matf_->A_exchange(idx) : mat.A_exchange;
        using detail::grad_x; using detail::grad_y; using detail::grad_z;
        Vec3 gx = grad_x(m, g, ix, iy, iz);
        Vec3 gy = grad_y(m, g, ix, iy, iz);
        Vec3 gz = grad_z(m, g, ix, iy, iz);
        // e = A*(|∂m/∂x|² + |∂m/∂y|² + |∂m/∂z|²) [J/m³]
        edens[idx] = A * (gx.dot(gx) + gy.dot(gy) + gz.dot(gz));
    }
    return edens;
}

}  // namespace micromag
