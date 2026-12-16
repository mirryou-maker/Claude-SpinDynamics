#pragma once

#include "effective_field.hpp"
#include "material_field.hpp"

namespace micromag {

// BulkDMIField — bulk DMI (mumax3 Dbulk), B20 compounds (MnSi, FeGe).
// e_DMI = D m·(∇×m),  H = (2D/μ₀Ms) ∇×m
// D > 0: right-handed helicity (Bloch skyrmion)
class BulkDMIField : public IEffectiveField {
public:
    explicit BulkDMIField(Real D = 0.0) : D_(D) {}

    void accumulate(const VectorField3D& m,
                    const Material& mat,
                    VectorField3D& H_out) const override;

    Real energy(const VectorField3D& m,
                const Material& mat) const override;

    ScalarField3D energy_density(const VectorField3D& m,
                                  const Material& mat) const override;

    const char* name() const override { return "BulkDMI"; }

    Real D() const     { return D_; }
    void set_D(Real D) { D_ = D; }

    // mumax3-style boundary handling. Default (false) applies the free-boundary
    // DMI condition dm/dn = (D/2A)(n_hat x m) at missing neighbours (the ghost
    // enters both the DMI gradient and, as a correction added here, the exchange
    // Laplacian). true = legacy naive stencil (mumax3 OpenBC=1); a uniform film
    // then becomes a spurious equilibrium (no Rohart-Thiaville edge canting).
    bool open_bc() const      { return open_bc_; }
    void set_open_bc(bool ob) { open_bc_ = ob; }

    // Per-cell Ms from a MaterialField3D (uniform D kept), matching the GPU
    // set_material_field and ExchangeField/UniaxialAnisotropyField so a granular
    // sample drives DMI's 1/(mu0 Ms) prefactor per cell. Only the FIELD depends
    // on Ms; the DMI energy is Ms-independent.
    void set_material_field(const MaterialField3D* matf) { matf_ = matf; }
    bool has_material_field() const { return matf_ != nullptr; }

private:
    Real D_;
    bool open_bc_ = false;
    const MaterialField3D* matf_ = nullptr;
};

// InterfacialDMIField — interfacial DMI (mumax3 Dind), HM/FM interfaces.
// Film normal ẑ; xy-plane interaction.
// H_x = (2D/μ₀Ms) ∂mz/∂x,  H_y = (2D/μ₀Ms) ∂mz/∂y,
// H_z = -(2D/μ₀Ms)(∂mx/∂x + ∂my/∂y)
// D > 0: inward Néel skyrmion (Pt/Co sign convention)
class InterfacialDMIField : public IEffectiveField {
public:
    explicit InterfacialDMIField(Real D = 0.0) : D_(D) {}

    void accumulate(const VectorField3D& m,
                    const Material& mat,
                    VectorField3D& H_out) const override;

    Real energy(const VectorField3D& m,
                const Material& mat) const override;

    ScalarField3D energy_density(const VectorField3D& m,
                                  const Material& mat) const override;

    const char* name() const override { return "InterfacialDMI"; }

    Real D() const     { return D_; }
    void set_D(Real D) { D_ = D; }

    // Free-boundary DMI condition dm/dn = -(D/2A)(z_hat x n_hat) x m in the sign
    // convention of this class (Rohart-Thiaville; see dmi.cpp). Default false = condition applied (mumax3 default);
    // true = legacy naive stencil (mumax3 OpenBC=1).
    bool open_bc() const      { return open_bc_; }
    void set_open_bc(bool ob) { open_bc_ = ob; }

    // Per-cell Ms from a MaterialField3D (uniform D kept), matching the GPU
    // set_material_field and ExchangeField/UniaxialAnisotropyField so a granular
    // sample drives DMI's 1/(mu0 Ms) prefactor per cell. Only the FIELD depends
    // on Ms; the DMI energy is Ms-independent.
    void set_material_field(const MaterialField3D* matf) { matf_ = matf; }
    bool has_material_field() const { return matf_ != nullptr; }

private:
    Real D_;
    bool open_bc_ = false;
    const MaterialField3D* matf_ = nullptr;
};

// AnisotropicInterfacialDMIField — interfacial DMI with independent constants
// along x and y (film normal ẑ). Two constants Dx, Dy [J/m^2]:
//   w = Dx (mz ∂x mx − mx ∂x mz) + Dy (mz ∂y my − my ∂y mz)
// H_x = (2Dx/μ₀Ms) ∂mz/∂x,  H_y = (2Dy/μ₀Ms) ∂mz/∂y,
// H_z = -(2/μ₀Ms)(Dx ∂mx/∂x + Dy ∂my/∂y)
// Dx = Dy = D reproduces InterfacialDMIField(D) exactly (same sign convention,
// stencil and free-boundary treatment; each axis uses its own constant in the
// boundary condition). Dx = -Dy is the D2d-type DMI that stabilises
// antiskyrmions.
class AnisotropicInterfacialDMIField : public IEffectiveField {
public:
    explicit AnisotropicInterfacialDMIField(Real Dx = 0.0, Real Dy = 0.0)
        : Dx_(Dx), Dy_(Dy) {}

    void accumulate(const VectorField3D& m,
                    const Material& mat,
                    VectorField3D& H_out) const override;

    Real energy(const VectorField3D& m,
                const Material& mat) const override;

    ScalarField3D energy_density(const VectorField3D& m,
                                  const Material& mat) const override;

    const char* name() const override { return "AnisotropicInterfacialDMI"; }

    Real Dx() const      { return Dx_; }
    Real Dy() const      { return Dy_; }
    void set_Dx(Real Dx) { Dx_ = Dx; }
    void set_Dy(Real Dy) { Dy_ = Dy; }

    // Free-boundary condition (see InterfacialDMIField); per axis it uses that
    // axis's constant (Dx at x faces, Dy at y faces). true = naive stencil.
    bool open_bc() const      { return open_bc_; }
    void set_open_bc(bool ob) { open_bc_ = ob; }

    // Per-cell Ms (uniform Dx, Dy kept), as for InterfacialDMIField.
    void set_material_field(const MaterialField3D* matf) { matf_ = matf; }
    bool has_material_field() const { return matf_ != nullptr; }

private:
    Real Dx_, Dy_;
    bool open_bc_ = false;
    const MaterialField3D* matf_ = nullptr;
};

}  // namespace micromag
