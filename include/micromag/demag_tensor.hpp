#pragma once

// demag_tensor.hpp — shared cell-pair demagnetising-tensor helpers used by
// EVERY open-BC / periodic kernel builder (CPU DemagField, GPU DemagFieldGPU
// device precompute, BatchedDemagGPU, DemagFieldPeriodic(GPU), layered).
//
// Near field: exact Newell (1993) 64-term alternating sum (DemagField::nxx/nxy
// for uniform cells, layered_pair_tensor_newell for unequal boxes).
//
// Far field: the 64-term sum cancels terms of size ~R^3 down to a result of
// size ~V/R^3 and loses all significant digits at a few hundred cells (cubic
// cells; much earlier for flat cells). For pairs with centre distance
//     rho = |r_c| / max(box dimensions) >= far_field_rho   (default 8)
// the tensor is instead the Gauss–Legendre quadrature of the point-dipole
// kernel (delta_ab/r^3 - 3 r_a r_b / r^5)/4pi over the two boxes. Per axis,
//     (1/a) int_0^a du int_0^b dv F(X+u-v) = int F(X+s) w(s) ds,
//     w(s) = |[0,a] ∩ [s,s+b]| / a  (piecewise linear, breakpoints
//            -b, min(0,a-b), max(0,a-b), a),
// so the 6-D box-box integral is an exact 3-D sum with n GL nodes per linear
// piece (n = 5 for rho < 24, 4 for rho < 64, 3 beyond). Measured tensor error
// <= 7e-14 relative (docs/design/layered_z_demag.md §4).
//
// Global switch: demag_far_field_rho() is read by every kernel builder at
// construction time. Default 8; set_demag_far_field_rho(0) or the environment
// variable MICROMAG_DEMAG_FAR_FIELD_RHO=0 restores the legacy pure-Newell
// kernels (bitwise identical to the pre-2026-12 code) for regression studies.
//
// The quadrature functions are header-inline and __host__ __device__ so the
// CUDA kernel precompute uses the identical arithmetic.

#include <cmath>

#if defined(__CUDACC__)
#define MM_DT_HD __host__ __device__
#else
#define MM_DT_HD
#endif

// Keep the device code compact: without this nvcc fully unrolls / specialises
// the node loops and the kernel-precompute PTX explodes (8.6 MB, ptxas > 5 min).
#if defined(__CUDA_ARCH__)
#define MM_DT_NOUNROLL _Pragma("unroll 1")
#else
#define MM_DT_NOUNROLL
#endif

namespace micromag {

// Symmetric cell-pair tensor (dimensionless).
struct DemagTensor6 {
    double xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
};

namespace demag_ff {

// Gauss–Legendre rule on [-1,1], n in {3,4,5}; node i (0-based).
MM_DT_HD inline void gl_rule(int n, int i, double& x, double& w) {
    if (n == 3) {
        const double X[3] = {-0.7745966692414834, 0.0, 0.7745966692414834};
        const double W[3] = {0.5555555555555556, 0.8888888888888888, 0.5555555555555556};
        x = X[i]; w = W[i];
    } else if (n == 4) {
        const double X[4] = {-0.8611363115940526, -0.3399810435848563,
                              0.3399810435848563,  0.8611363115940526};
        const double W[4] = {0.3478548451374538, 0.6521451548625461,
                             0.6521451548625461, 0.3478548451374538};
        x = X[i]; w = W[i];
    } else {   // n == 5
        const double X[5] = {-0.9061798459386640, -0.5384693101056831, 0.0,
                              0.5384693101056831,  0.9061798459386640};
        const double W[5] = {0.2369268850561891, 0.4786286704993665, 0.5688888888888889,
                             0.4786286704993665, 0.2369268850561891};
        x = X[i]; w = W[i];
    }
}

// GL order used at distance rho (in units of the largest box dimension).
MM_DT_HD inline int order_for_rho(double rho) {
    return (rho < 24.0) ? 5 : (rho < 64.0) ? 4 : 3;
}

// 1-D overlap-weighted nodes: a = target length, b = source length.
// Writes up to 3n (<= 15) nodes; returns the count.
MM_DT_HD inline int nodes1d(double a, double b, int n, double* s_out, double* w_out) {
    const double amb = a - b;
    const double br[4] = {-b, (amb < 0.0 ? amb : 0.0), (amb > 0.0 ? amb : 0.0), a};
    int cnt = 0;
    MM_DT_NOUNROLL
    for (int seg = 0; seg < 3; ++seg) {
        const double p = br[seg], q = br[seg + 1];
        if (!(q > p)) continue;
        const double half = 0.5 * (q - p);
        MM_DT_NOUNROLL
        for (int i = 0; i < n; ++i) {
            double gx, gw;
            gl_rule(n, i, gx, gw);
            const double s  = p + (gx + 1.0) * half;
            const double hi = (a < s + b) ? a : s + b;
            const double lo = (0.0 > s) ? 0.0 : s;
            const double ov = (hi - lo > 0.0) ? hi - lo : 0.0;
            s_out[cnt] = s;
            w_out[cnt] = gw * half * ov / a;
            ++cnt;
        }
    }
    return cnt;
}

// Quadrature tensor between a target box [X, X+ax]x[Y, Y+ay]x[Z, Z+az] and a
// source box [0,bx]x[0,by]x[0,bz] (X, Y, Z = target-minus-source lower-corner
// offset), n GL nodes per linear piece. Same sign convention as Newell's nxx/nxy.
MM_DT_HD inline DemagTensor6 quadrature(double X, double Y, double Z,
                                        double ax, double ay, double az,
                                        double bx, double by, double bz, int n) {
    double sx[15], wx[15], sy[15], wy[15], sz[15], wz[15];
    const int nxn = nodes1d(ax, bx, n, sx, wx);
    const int nyn = nodes1d(ay, by, n, sy, wy);
    const int nzn = nodes1d(az, bz, n, sz, wz);
    double xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
    MM_DT_NOUNROLL
    for (int a = 0; a < nxn; ++a) {
        const double rx = X + sx[a];
        MM_DT_NOUNROLL
        for (int b = 0; b < nyn; ++b) {
            const double ry = Y + sy[b];
            const double wab = wx[a] * wy[b];
            MM_DT_NOUNROLL
            for (int c = 0; c < nzn; ++c) {
                const double rz = Z + sz[c];
                const double r2 = rx * rx + ry * ry + rz * rz;
                const double ir2 = 1.0 / r2;
                const double ir3 = ir2 / sqrt(r2);
                const double w   = wab * wz[c] * ir3;
                const double w3  = 3.0 * w * ir2;
                xx += w - w3 * rx * rx;
                yy += w - w3 * ry * ry;
                zz += w - w3 * rz * rz;
                xy -= w3 * rx * ry;
                xz -= w3 * rx * rz;
                yz -= w3 * ry * rz;
            }
        }
    }
    const double norm = 1.0 / (4.0 * 3.14159265358979323846);
    DemagTensor6 T;
    T.xx = xx * norm; T.yy = yy * norm; T.zz = zz * norm;
    T.xy = xy * norm; T.xz = xz * norm; T.yz = yz * norm;
    return T;
}

// rho for two boxes: centre offset (cx, cy, cz) / largest dimension L.
MM_DT_HD inline double rho(double cx, double cy, double cz, double L) {
    return sqrt(cx * cx + cy * cy + cz * cz) / L;
}

// Uniform cells (dx, dy, dz) at integer offset (ix, iy, iz): far-field test.
MM_DT_HD inline bool uniform_is_far(int ix, int iy, int iz,
                                    double dx, double dy, double dz, double rho_ff) {
    if (!(rho_ff > 0.0)) return false;
    double L = dx > dy ? dx : dy;
    L = L > dz ? L : dz;
    return rho(ix * dx, iy * dy, iz * dz, L) >= rho_ff;
}

// Uniform cells: quadrature tensor at integer offset (ix, iy, iz).
MM_DT_HD inline DemagTensor6 uniform_quadrature(int ix, int iy, int iz,
                                                double dx, double dy, double dz) {
    double L = dx > dy ? dx : dy;
    L = L > dz ? L : dz;
    const double r = rho(ix * dx, iy * dy, iz * dz, L);
    return quadrature(ix * dx, iy * dy, iz * dz, dx, dy, dz, dx, dy, dz,
                      order_for_rho(r));
}

}  // namespace demag_ff

// ---------------------------------------------------------------------------
// Host-side API
// ---------------------------------------------------------------------------

// Global far-field switch radius (in units of the largest box dimension).
// Initialised from MICROMAG_DEMAG_FAR_FIELD_RHO (if set) else 8.0; <= 0
// disables the switch (legacy pure-Newell kernels). Read by kernel builders at
// construction time — objects built earlier keep their kernel.
double demag_far_field_rho();
void   set_demag_far_field_rho(double rho);

// Uniform-cell pair tensor at integer offset (ix, iy, iz), target-minus-source:
// exact Newell (DemagField::nxx / nxy, bitwise the legacy values) for
// rho < rho_ff, quadrature beyond. rho_ff <= 0 → always Newell.
DemagTensor6 uniform_pair_tensor(int ix, int iy, int iz,
                                 double dx, double dy, double dz, double rho_ff);

// Pure Newell (legacy) uniform-cell pair tensor.
DemagTensor6 uniform_pair_tensor_newell(int ix, int iy, int iz,
                                        double dx, double dy, double dz);

// Real-space uniform kernel on the non-negative octant (kx, ky, kz) in
// [0,nx)x[0,ny)x[0,nz), all 6 components, x fastest:
//   out[(kx + nx*(ky + ny*kz))] (OpenMP-parallel).
// Used by DemagField and BatchedDemagGPU (CPU-built kernels).
void uniform_kernel_octant(int nx, int ny, int nz, double dx, double dy, double dz,
                           double rho_ff, DemagTensor6* out);

// Periodic (image-sum) real-space kernel on the full unpadded grid:
//   out[kx + nx*(ky + ny*kz)] = sum_{|n_i| <= n_rep} T(k_min + n * (nx,ny,nz))
// with k_min the minimum-image offset of (kx, ky, kz). Each image term is
// uniform_pair_tensor(..., rho_ff). Used by DemagFieldPeriodic(GPU).
void periodic_kernel_real(int nx, int ny, int nz, double dx, double dy, double dz,
                          int n_rep, double rho_ff, DemagTensor6* out);

}  // namespace micromag
