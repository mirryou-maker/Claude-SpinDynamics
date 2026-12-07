#include "micromag/vtk_writer.hpp"

#include <cstdio>
#include <stdexcept>

namespace micromag {

void write_vtk_legacy(const std::string& filename,
                      const VectorField3D& field,
                      const std::string& field_name) {
    // C stdio (FILE*) rather than std::ofstream: the C++ filebuf flush/close
    // deadlocks in the CUDA-linked build (see save_ovf in ovf_io.cpp).
    FILE* f = std::fopen(filename.c_str(), "wb");
    if (!f) {
        throw std::runtime_error("Cannot open file for writing: " + filename);
    }

    const auto& g = field.grid();
    const Index n = g.size();

    std::fputs("# vtk DataFile Version 3.0\n", f);
    std::fputs("Micromag output\n", f);
    std::fputs("ASCII\n", f);
    if (!g.is_uniform_z()) {
        // Layered grid: a rectilinear grid carries the true (non-uniform) cell
        // centre z coordinates; x/y are the uniform cell centres.
        std::fputs("DATASET RECTILINEAR_GRID\n", f);
        std::fprintf(f, "DIMENSIONS %lld %lld %lld\n",
                     (long long)g.nx(), (long long)g.ny(), (long long)g.nz());
        std::fprintf(f, "X_COORDINATES %lld double\n", (long long)g.nx());
        for (Index i = 0; i < g.nx(); ++i)
            std::fprintf(f, "%.17g\n", (double)g.cell_center(i, 0, 0).x);
        std::fprintf(f, "Y_COORDINATES %lld double\n", (long long)g.ny());
        for (Index j = 0; j < g.ny(); ++j)
            std::fprintf(f, "%.17g\n", (double)g.cell_center(0, j, 0).y);
        std::fprintf(f, "Z_COORDINATES %lld double\n", (long long)g.nz());
        for (Index k = 0; k < g.nz(); ++k)
            std::fprintf(f, "%.17g\n", (double)g.cell_center(0, 0, k).z);
    } else {
        std::fputs("DATASET STRUCTURED_POINTS\n", f);
        std::fprintf(f, "DIMENSIONS %lld %lld %lld\n",
                     (long long)g.nx(), (long long)g.ny(), (long long)g.nz());
        std::fprintf(f, "ORIGIN %g %g %g\n",
                     (double)(g.dx() * 0.5), (double)(g.dy() * 0.5), (double)(g.dz() * 0.5));
        std::fprintf(f, "SPACING %g %g %g\n",
                     (double)g.dx(), (double)g.dy(), (double)g.dz());
    }
    std::fprintf(f, "POINT_DATA %lld\n", (long long)n);
    std::fprintf(f, "VECTORS %s double\n", field_name.c_str());

    for (Index idx = 0; idx < n; ++idx) {
        const Vec3& v = field[idx];
        std::fprintf(f, "%g %g %g\n", (double)v.x, (double)v.y, (double)v.z);
    }
    std::fclose(f);
}

}  // namespace micromag
