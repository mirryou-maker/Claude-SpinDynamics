#include "micromag/zeeman.hpp"

namespace micromag {

void ZeemanField::accumulate(const VectorField3D& m,
                              const Material& /*mat*/,
                              VectorField3D& H_out) const {
    const Index N = m.size();
    #pragma omp parallel for schedule(static) if(N > 4096)
    for (Index idx = 0; idx < N; ++idx)
        H_out[idx] += H_ext_;
}

Real ZeemanField::energy(const VectorField3D& m, const Material& mat) const {
    const StructuredGrid& g = m.grid();
    if (!g.is_uniform_z()) {   // layered grid: per-layer cell volume
        Real E = 0;
        for (Index idx = 0; idx < m.size(); ++idx)
            E += m[idx].dot(H_ext_) * g.cell_volume_at(idx);
        return -constants::mu_0 * mat.Ms * E;
    }
    Real sum = 0;
    for (Index idx = 0; idx < m.size(); ++idx)
        sum += m[idx].dot(H_ext_);
    return -constants::mu_0 * mat.Ms * sum * g.cell_volume();
}

ScalarField3D ZeemanField::energy_density(const VectorField3D& m,
                                           const Material& mat) const {
    ScalarField3D edens(m.grid());
    const Real prefac = -constants::mu_0 * mat.Ms;
    for (Index i = 0; i < m.size(); ++i)
        edens[i] = prefac * m[i].dot(H_ext_);
    return edens;
}

}  // namespace micromag
