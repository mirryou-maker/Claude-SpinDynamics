#pragma once

// dmi_gpu.hpp — GPU-accelerated DMI fields (Bulk and Interfacial).
// Same interface as BulkDMIField / InterfacialDMIField — drop-in replacements.
// Requires MICROMAG_CUDA=1.

#ifdef MICROMAG_CUDA

#include "dmi.hpp"
#include "effective_field.hpp"
#include "effective_field_gpu_iface.hpp"
#include "field.hpp"
#include "grid.hpp"
#include "material.hpp"
#include "material_field.hpp"
#include "types.hpp"

namespace micromag {

// ---------------------------------------------------------------------------
// BulkDMIFieldGPU  H = (2D/μ₀Ms) ∇×m  (Bloch skyrmion, D > 0)
// ---------------------------------------------------------------------------
class BulkDMIFieldGPU : public IEffectiveField, public IEffectiveFieldGPU {
public:
    explicit BulkDMIFieldGPU(const StructuredGrid& grid, Real D = 0.0);
    ~BulkDMIFieldGPU();

    BulkDMIFieldGPU(const BulkDMIFieldGPU&)            = delete;
    BulkDMIFieldGPU& operator=(const BulkDMIFieldGPU&) = delete;

    void accumulate(const VectorField3D& m, const Material& mat,
                    VectorField3D& H_out) const override;
    Real energy(const VectorField3D& m, const Material& mat) const override;
    ScalarField3D energy_density(const VectorField3D& m,
                                  const Material& mat) const override;
    const char* name() const override { return "BulkDMIGPU"; }

    // G-path: add H_DMI to d_H_out (both [3×N] component-major, on GPU).
    void accumulate_gpu_ptr(const GReal* d_m, const Material& mat,
                             GReal* d_H_out) const;

    // Redirect kernels to an external stream (single-stream compositor mode).
    // REQUIRED so FieldSumGPU can run this field serially with the others on one
    // stream; without it the field stays on its own stream and races on d_H_out.
    void set_stream(void* s) { stream_ = s; stream_owned_ = false; }

    // Free-boundary DMI condition (Rohart-Thiaville, mumax3 default). false
    // (default) = condition applied; true = legacy naive stencil (OpenBC).
    bool open_bc() const      { return open_bc_; }
    void set_open_bc(bool ob) { open_bc_ = ob; bump_revision(); }

    Real D() const       { return D_; }
    void set_D(Real D)   { D_ = D; bump_revision();   }

    // Per-cell D: upload D_per_cell [J/m²] and Ms_per_cell [A/m] ScalarField3D
    // arrays to activate per-cell mode where prefac_i = 2*D_i/(mu0*Ms_i).
    // Call again to update; call clear_D_field() to revert to uniform mode.
    void set_D_field(const ScalarField3D& D_field, const ScalarField3D& Ms_field);
    void clear_D_field();
    bool has_D_field() const { return d_D_field_ != nullptr; }

    // Per-cell Ms from a MaterialField3D while keeping the uniform D_ (parity
    // with ExchangeFieldGPU/UniaxialAnisotropyFieldGPU set_material_field, so
    // a granular MaterialField3D drives DMI's 1/(mu0 Ms) prefactor per cell).
    void set_material_field(const MaterialField3D& matf);

private:
    Index  nx_, ny_, nz_;
    Real   dx_, dy_, dz_;
    size_t N_;
    Real   D_;
    bool open_bc_ = false;

    void*   d_m_scratch_ = nullptr;
    void*   d_H_scratch_ = nullptr;
    void*   stream_      = nullptr;
    bool    stream_owned_ = true;

    // Per-cell buffers (null = uniform mode)
    double* d_D_field_  = nullptr;  // [N] — D_bulk per cell
    double* d_Ms_field_ = nullptr;  // [N] — Ms per cell
};

// ---------------------------------------------------------------------------
// InterfacialDMIFieldGPU  H = (2D/μ₀Ms)(∂mz/∂x, ∂mz/∂y, -∇_xy·m_xy)
// ---------------------------------------------------------------------------
class InterfacialDMIFieldGPU : public IEffectiveField, public IEffectiveFieldGPU {
public:
    explicit InterfacialDMIFieldGPU(const StructuredGrid& grid, Real D = 0.0);
    ~InterfacialDMIFieldGPU();

    InterfacialDMIFieldGPU(const InterfacialDMIFieldGPU&)            = delete;
    InterfacialDMIFieldGPU& operator=(const InterfacialDMIFieldGPU&) = delete;

    void accumulate(const VectorField3D& m, const Material& mat,
                    VectorField3D& H_out) const override;
    Real energy(const VectorField3D& m, const Material& mat) const override;
    ScalarField3D energy_density(const VectorField3D& m,
                                  const Material& mat) const override;
    const char* name() const override { return "InterfacialDMIGPU"; }

    void accumulate_gpu_ptr(const GReal* d_m, const Material& mat,
                             GReal* d_H_out) const;

    // Redirect kernels to an external stream (single-stream compositor mode).
    // REQUIRED so FieldSumGPU runs this field serially with the others on one
    // stream; without it the field stays on its own stream and races on d_H_out.
    void set_stream(void* s) { stream_ = s; stream_owned_ = false; }

    // Free-boundary DMI condition (Rohart-Thiaville, mumax3 default). false
    // (default) = condition applied; true = legacy naive stencil (OpenBC).
    bool open_bc() const      { return open_bc_; }
    void set_open_bc(bool ob) { open_bc_ = ob; bump_revision(); }

    Real D() const       { return D_; }
    void set_D(Real D)   { D_ = D; bump_revision();   }

    void set_D_field(const ScalarField3D& D_field, const ScalarField3D& Ms_field);
    void clear_D_field();
    bool has_D_field() const { return d_D_field_ != nullptr; }

    // Per-cell Ms from a MaterialField3D while keeping the uniform D_ (parity
    // with ExchangeFieldGPU/UniaxialAnisotropyFieldGPU set_material_field, so
    // a granular MaterialField3D drives DMI's 1/(mu0 Ms) prefactor per cell).
    void set_material_field(const MaterialField3D& matf);

private:
    Index  nx_, ny_, nz_;
    Real   dx_, dy_, dz_;
    size_t N_;
    Real   D_;
    bool open_bc_ = false;

    void*   d_m_scratch_ = nullptr;
    void*   d_H_scratch_ = nullptr;
    void*   stream_      = nullptr;
    bool    stream_owned_ = true;

    double* d_D_field_  = nullptr;
    double* d_Ms_field_ = nullptr;
};

// ---------------------------------------------------------------------------
// AnisotropicInterfacialDMIFieldGPU  (Dx, Dy)
// H = (2/μ₀Ms)(Dx ∂mz/∂x, Dy ∂mz/∂y, -(Dx ∂mx/∂x + Dy ∂my/∂y))
// Dx = Dy reproduces InterfacialDMIFieldGPU; Dx = -Dy is D2d (antiskyrmions).
// Uniform Dx, Dy; optional per-cell Ms (set_material_field).
// ---------------------------------------------------------------------------
class AnisotropicInterfacialDMIFieldGPU : public IEffectiveField, public IEffectiveFieldGPU {
public:
    explicit AnisotropicInterfacialDMIFieldGPU(const StructuredGrid& grid,
                                                Real Dx = 0.0, Real Dy = 0.0);
    ~AnisotropicInterfacialDMIFieldGPU();

    AnisotropicInterfacialDMIFieldGPU(const AnisotropicInterfacialDMIFieldGPU&)            = delete;
    AnisotropicInterfacialDMIFieldGPU& operator=(const AnisotropicInterfacialDMIFieldGPU&) = delete;

    void accumulate(const VectorField3D& m, const Material& mat,
                    VectorField3D& H_out) const override;
    Real energy(const VectorField3D& m, const Material& mat) const override;
    ScalarField3D energy_density(const VectorField3D& m,
                                  const Material& mat) const override;
    const char* name() const override { return "AnisotropicInterfacialDMIGPU"; }

    void accumulate_gpu_ptr(const GReal* d_m, const Material& mat,
                             GReal* d_H_out) const override;

    // Single-stream compositor mode (required by FieldSumGPU, see the other DMI fields).
    void set_stream(void* s) override { stream_ = s; stream_owned_ = false; }

    bool open_bc() const      { return open_bc_; }
    void set_open_bc(bool ob) { open_bc_ = ob; bump_revision(); }

    Real Dx() const        { return Dx_; }
    Real Dy() const        { return Dy_; }
    void set_Dx(Real Dx)   { Dx_ = Dx; bump_revision(); }
    void set_Dy(Real Dy)   { Dy_ = Dy; bump_revision(); }

    // Per-cell Ms (uniform Dx, Dy kept). clear_material_field() reverts to mat.Ms.
    void set_material_field(const MaterialField3D& matf);
    void clear_material_field();
    bool has_material_field() const { return d_Ms_field_ != nullptr; }

private:
    Index  nx_, ny_, nz_;
    Real   dx_, dy_;
    size_t N_;
    Real   Dx_, Dy_;
    bool open_bc_ = false;

    void*   d_m_scratch_ = nullptr;
    void*   d_H_scratch_ = nullptr;
    void*   stream_      = nullptr;
    bool    stream_owned_ = true;

    double* d_Ms_field_ = nullptr;  // [N] per-cell Ms (null = uniform mat.Ms)
};

}  // namespace micromag

#endif // MICROMAG_CUDA
