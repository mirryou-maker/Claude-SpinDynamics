// batched_llg_gpu.cu — Task 2 Phase 2.1: multi-cell replica-batched LLG.
// Batched Depondt–Mertens step over R replicas × N cells with local fields
// (exchange Neumann + uniaxial + Zeeman) + Slonczewski STT + FDT thermal.
// Uniform or layered (per-layer thickness) grids.
// See the header for layout. Requires MICROMAG_CUDA=1.

#ifdef MICROMAG_CUDA

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "micromag/batched_llg_gpu.hpp"
#include "micromag/batched_demag_gpu.hpp"
#include "micromag/gpu_backend.hpp"   // G0-1 runtime wrappers, G0-2 GPU_LAUNCH
#include "micromag/gpu_rng.hpp"       // G0-4 device Philox helper
#include "micromag/gpu_real.hpp"
#include "micromag/types.hpp"
#include "micromag/spin_torque.hpp"  // gilbert_to_ll_mxmxv

namespace micromag {

namespace mg = micromag::gpu;

namespace {

constexpr int TPB = 256;

// F2: SoA layout of the derived per-replica coefficients d_prm_[k*R + r].
enum : int { P_PREX = 0, P_PREY, P_TWOK, P_EX, P_EY, P_EZ, P_MS, P_ALPHA,
             P_GP, P_G0H, P_K1, P_K2, kNP };
inline int nblocks(long n) { return int((n + TPB - 1) / TPB); }

// H_eff = H_exchange(Neumann) + H_uniaxial + H_Zeeman  for every (replica,cell).
// One thread per (r,cell). Reads neighbours within the SAME replica.
// z bonds use per-layer coefficients cz[iz] (to iz+1) and cz[nz+iz] (to iz-1):
// 2A/(μ0Ms dz²) on a uniform grid, 2A/(μ0Ms t_k h_{k±½}) (flux form) on a layered one.
__global__ void field_kernel(GReal* __restrict__ H, const GReal* __restrict__ m,
                             int R, int nx, int ny, int nz,
                             const double* __restrict__ prm,             // F2 [kNP*R]
                             const double* __restrict__ czr,             // [R*2nz]
                             double Hx, double Hy, double Hz)
{
    const long N = long(nx) * ny * nz;
    long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= R * N) return;
    const int r = int(tid / N);
    const long idx = tid - long(r) * N;
    const long base = long(r) * 3 * N;
    // F2 per-replica coefficients (host-derived with the pre-F2 expressions)
    const double pre_x = prm[P_PREX * R + r], pre_y = prm[P_PREY * R + r];   // 2A/(μ0Ms d²)
    const double two_K1_over_mu0Ms = prm[P_TWOK * R + r];
    const double ex = prm[P_EX * R + r], ey = prm[P_EY * R + r], ez = prm[P_EZ * R + r];
    const double* cz = czr + long(r) * 2 * nz;

    const int iz = int(idx / (long(nx) * ny));
    const int iy = int((idx / nx) % ny);
    const int ix = int(idx % nx);

    const double mx = m[base + 0*N + idx];
    const double my = m[base + 1*N + idx];
    const double mz = m[base + 2*N + idx];

    // exchange Laplacian (Neumann: out-of-range bond uses centre → contributes 0)
    double lx = 0, ly = 0, lz = 0;
    #define ADDB(cond, nidx, pre) if (cond) { long ni = (nidx); \
        lx += (double(m[base+0*N+ni]) - mx) * (pre); \
        ly += (double(m[base+1*N+ni]) - my) * (pre); \
        lz += (double(m[base+2*N+ni]) - mz) * (pre); }
    ADDB(ix+1 <  nx, idx + 1,              pre_x)
    ADDB(ix-1 >= 0,  idx - 1,              pre_x)
    ADDB(iy+1 <  ny, idx + nx,             pre_y)
    ADDB(iy-1 >= 0,  idx - nx,             pre_y)
    ADDB(iz+1 <  nz, idx + long(nx)*ny,    cz[iz])
    ADDB(iz-1 >= 0,  idx - long(nx)*ny,    cz[nz + iz])
    #undef ADDB

    // uniaxial: (2K1/μ0Ms)(m·û)û
    const double mdotu = mx*ex + my*ey + mz*ez;
    const double ax = two_K1_over_mu0Ms * mdotu;

    H[base + 0*N + idx] = static_cast<GReal>(lx + ax*ex + Hx);
    H[base + 1*N + idx] = static_cast<GReal>(ly + ax*ey + Hy);
    H[base + 2*N + idx] = static_cast<GReal>(lz + ax*ez + Hz);
}

// H += σ_r · η,  σ_r per replica (per-cell T = replica T). Philox keyed by
// (seed, subsequence = r*N+cell, offset). Same offset in predictor & corrector.
// Cell volume per layer: V = Vk[idx / nxy] (σ ∝ 1/sqrt(V_k) on a layered grid).
__global__ void thermal_kernel(GReal* __restrict__ H, const double* __restrict__ Tarr,
                               int R, long N, const double* __restrict__ prm,
                               const double* __restrict__ Vk, long nxy,
                               double dt, unsigned seed,
                               unsigned long long offset, unsigned long long rng_off)
{
    long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= R * N) return;
    const int r = int(tid / N);
    const long idx = tid - long(r) * N;
    const double T = Tarr[r];
    const double Ms = prm[P_MS * R + r], alpha = prm[P_ALPHA * R + r];   // F2
    if (!(T > 0.0) || !(Ms > 0.0)) return;
    const double V = Vk[idx / nxy];
    const double mu0 = 4.0e-7 * 3.14159265358979323846;
    const double gamma0 = 1.760859630e11;
    const double sigma = sqrt(2.0 * alpha * 1.380649e-23 * T /
                              (mu0*mu0 * Ms * gamma0 * V * dt));
    double e0, e1, e2;
    gpu::philox_normal3(seed, (unsigned long long)tid + rng_off, offset, e0, e1, e2);
    const long base = long(r) * 3 * N;
    H[base + 0*N + idx] = static_cast<GReal>(double(H[base+0*N+idx]) + sigma*e0);
    H[base + 1*N + idx] = static_cast<GReal>(double(H[base+1*N+idx]) + sigma*e1);
    H[base + 2*N + idx] = static_cast<GReal>(double(H[base+2*N+idx]) + sigma*e2);
}

// ω = gp(H + α m×H) + ω_STT,  ω_STT = −a_J(m×p̂) − b_J p̂,
// a_J = base_r·ε(m·p̂), base_r = γ₀ħ J[r]/(e Ms d), b_J = −β a_J.
__global__ void omega_kernel(GReal* __restrict__ w, const GReal* __restrict__ m,
                             const GReal* __restrict__ H, const double* __restrict__ Jarr,
                             int R, long N, const double* __restrict__ prm,
                             double Pval, double lam2,
                             double px, double py, double pz)
{
    long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= R * N) return;
    const int r = int(tid / N);
    // F2 per-replica coefficients
    const double gp = prm[P_GP * R + r], alpha = prm[P_ALPHA * R + r];
    const double g0hbar_over_2eMsd = prm[P_G0H * R + r];
    const double k1 = prm[P_K1 * R + r], k2 = prm[P_K2 * R + r];
    const long idx = tid - long(r) * N;
    const long base = long(r) * 3 * N;
    const double mx = m[base+0*N+idx], my = m[base+1*N+idx], mz = m[base+2*N+idx];
    const double hx = H[base+0*N+idx], hy = H[base+1*N+idx], hz = H[base+2*N+idx];
    // m×H
    const double cx = my*hz - mz*hy, cy = mz*hx - mx*hz, cz = mx*hy - my*hx;
    double wx = gp*(hx + alpha*cx), wy = gp*(hy + alpha*cy), wz = gp*(hz + alpha*cz);
    // STT
    const double mdotp = mx*px + my*py + mz*pz;
    const double eps = Pval * lam2 / ((lam2 + 1.0) + (lam2 - 1.0)*mdotp);
    // (k1, k2) = Gilbert->LL map of (1, -beta) (host side)
    const double aj0 = g0hbar_over_2eMsd * Jarr[r] * eps;
    const double aj = aj0 * k1;
    const double bj = aj0 * k2;
    const double mpx = my*pz - mz*py, mpy = mz*px - mx*pz, mpz = mx*py - my*px;
    wx += -aj*mpx - bj*px; wy += -aj*mpy - bj*py; wz += -aj*mpz - bj*pz;
    w[base+0*N+idx] = static_cast<GReal>(wx);
    w[base+1*N+idx] = static_cast<GReal>(wy);
    w[base+2*N+idx] = static_cast<GReal>(wz);
}

// Rodrigues rotation of m_in about ω̂ by θ=|ω|dt → m_out (component-major, R·N).
__global__ void rotate_kernel(GReal* __restrict__ m_out, const GReal* __restrict__ m_in,
                              const GReal* __restrict__ w, int R, long N, double dt)
{
    long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= R * N) return;
    const int r = int(tid / N);
    const long idx = tid - long(r) * N;
    const long base = long(r) * 3 * N;
    const double wx = w[base+0*N+idx], wy = w[base+1*N+idx], wz = w[base+2*N+idx];
    const double mx = m_in[base+0*N+idx], my = m_in[base+1*N+idx], mz = m_in[base+2*N+idx];
    const double wn = sqrt(wx*wx + wy*wy + wz*wz);
    if (wn < 1e-30) {
        m_out[base+0*N+idx] = static_cast<GReal>(mx);
        m_out[base+1*N+idx] = static_cast<GReal>(my);
        m_out[base+2*N+idx] = static_cast<GReal>(mz);
        return;
    }
    const double th = wn*dt, s = sin(th), c = cos(th);
    const double ex = wx/wn, ey = wy/wn, ez = wz/wn;
    const double kx = ey*mz - ez*my, ky = ez*mx - ex*mz, kz = ex*my - ey*mx;
    const double edm = ex*mx + ey*my + ez*mz;
    m_out[base+0*N+idx] = static_cast<GReal>(mx*c + kx*s + ex*edm*(1.0-c));
    m_out[base+1*N+idx] = static_cast<GReal>(my*c + ky*s + ey*edm*(1.0-c));
    m_out[base+2*N+idx] = static_cast<GReal>(mz*c + kz*s + ez*edm*(1.0-c));
}

// F2 heterogeneous-Ms demag source: out = Ms_r · m (the batched demag then runs
// with Ms = 1; it is linear in M, so H_r = −N·(Ms_r m_r)).
__global__ void scale_ms_kernel(GReal* __restrict__ out, const GReal* __restrict__ m,
                                const double* __restrict__ prm, int R, long N3) {
    long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * N3) return;
    const int r = int(i / N3);
    out[i] = static_cast<GReal>(prm[P_MS * R + r] * double(m[i]));
}

__global__ void avg_kernel(GReal* __restrict__ out, const GReal* __restrict__ a,
                           const GReal* __restrict__ b, long n) {
    long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = static_cast<GReal>(0.5*(double(a[i]) + double(b[i])));
}

}  // namespace

// ---------------------------------------------------------------------------
BatchedLLGGPU::BatchedLLGGPU(int R, const StructuredGrid& grid,
                             const BatchedLLGConfig& cfg, Real dt, unsigned seed)
    : R_(R), nx_(int(grid.nx())), ny_(int(grid.ny())), nz_(int(grid.nz())),
      dx_(grid.dx()), dy_(grid.dy()),
      grid_(grid), dt_(dt), seed_(seed), cfg_(cfg)
{
    if (R <= 0)        throw std::invalid_argument("BatchedLLGGPU: R must be > 0");
    if (dt <= Real{0}) throw std::invalid_argument("BatchedLLGGPU: dt must be > 0");
    if (cfg.Ms <= Real{0}) throw std::invalid_argument("BatchedLLGGPU: Ms must be > 0");
    N_ = nx_ * ny_ * nz_;

    const Real en = std::sqrt(cfg_.easy.dot(cfg_.easy));
    if (en > Real{1e-30}) cfg_.easy = cfg_.easy / en;
    const Real pn = std::sqrt(cfg_.p.dot(cfg_.p));
    if (pn > Real{1e-30}) cfg_.p = cfg_.p / pn;

    const size_t n3 = size_t(R_) * 3 * N_;
    d_m_  = mg::malloc(n3 * sizeof(GReal));
    d_m0_ = mg::malloc(n3 * sizeof(GReal));
    d_H_  = mg::malloc(n3 * sizeof(GReal));
    d_w1_ = mg::malloc(n3 * sizeof(GReal));
    d_w2_ = mg::malloc(n3 * sizeof(GReal));
    d_J_  = mg::malloc(size_t(R_) * sizeof(double));
    d_T_  = mg::malloc(size_t(R_) * sizeof(double));
    mg::memset(d_J_, 0, size_t(R_) * sizeof(double));
    mg::memset(d_T_, 0, size_t(R_) * sizeof(double));

    // Per-layer cell volumes (shared by all replicas: geometry is shared).
    std::vector<double> Vk(static_cast<size_t>(nz_));
    for (int k = 0; k < nz_; ++k)
        Vk[size_t(k)] = grid.is_uniform_z() ? dx_*dy_*grid.dz() : dx_*dy_*grid.dz(k);
    d_V_  = mg::malloc(Vk.size() * sizeof(double));
    mg::memcpy(d_V_,  Vk.data(), Vk.size()*sizeof(double), mg::MemcpyKind::H2D);
    if (!grid.is_uniform_z()) {
        wlayer_.resize(size_t(nz_));
        const double ttot = grid.extent().z;
        for (int k = 0; k < nz_; ++k) wlayer_[size_t(k)] = grid.dz(k) / ttot;
    }

    // F2: per-replica coefficient buffers; every replica starts at the cfg
    // values (bitwise the pre-F2 run). The exchange z-bond table depends on
    // Ms (2A/μ0Ms), so it is stored per replica [R*2nz].
    d_cz_  = mg::malloc(size_t(R_) * 2 * size_t(nz_) * sizeof(double));
    d_prm_ = mg::malloc(size_t(kNP) * size_t(R_) * sizeof(double));
    Ms_r_.assign(size_t(R_), double(cfg_.Ms));
    K1_r_.assign(size_t(R_), double(cfg_.K1));
    alpha_r_.assign(size_t(R_), double(cfg_.alpha));
    d_r_.assign(size_t(R_), double(cfg_.d_free));
    easy_r_.resize(size_t(R_) * 3);
    for (int r = 0; r < R_; ++r) {
        easy_r_[size_t(r)*3+0] = cfg_.easy.x;
        easy_r_[size_t(r)*3+1] = cfg_.easy.y;
        easy_r_[size_t(r)*3+2] = cfg_.easy.z;
    }
    upload_params_();
    set_uniform(cfg_.easy.x, cfg_.easy.y, cfg_.easy.z);
}

BatchedLLGGPU::~BatchedLLGGPU() {
    delete demag_;
    mg::free(d_m_);  mg::free(d_m0_); mg::free(d_H_);
    mg::free(d_w1_); mg::free(d_w2_);
    mg::free(d_J_);  mg::free(d_T_);
    mg::free(d_cz_); mg::free(d_V_);
    mg::free(d_prm_); mg::free(d_mMs_);
}

void BatchedLLGGPU::enable_demag(bool force_layered) {
    if (demag_) return;
    demag_ = new BatchedDemagGPU(grid_, R_, force_layered);
}

void BatchedLLGGPU::set_J(const std::vector<double>& J) {
    if (int(J.size()) != R_) throw std::invalid_argument("set_J: size != R");
    mg::memcpy(d_J_, J.data(), J.size()*sizeof(double), mg::MemcpyKind::H2D);
}
void BatchedLLGGPU::set_T(const std::vector<double>& T) {
    if (int(T.size()) != R_) throw std::invalid_argument("set_T: size != R");
    mg::memcpy(d_T_, T.data(), T.size()*sizeof(double), mg::MemcpyKind::H2D);
}

void BatchedLLGGPU::set_uniform(double mx, double my, double mz) {
    double n = std::sqrt(mx*mx + my*my + mz*mz);
    if (n > 1e-30) { mx/=n; my/=n; mz/=n; }
    std::vector<GReal> buf(size_t(R_) * 3 * N_);
    for (int r = 0; r < R_; ++r) {
        GReal* b = buf.data() + size_t(r)*3*N_;
        for (int i = 0; i < N_; ++i) { b[0*N_+i]=GReal(mx); b[1*N_+i]=GReal(my); b[2*N_+i]=GReal(mz); }
    }
    mg::memcpy(d_m_, buf.data(), buf.size()*sizeof(GReal), mg::MemcpyKind::H2D);
}

void BatchedLLGGPU::set_state(const std::vector<double>& m) {
    if (int(m.size()) != R_ * 3 * N_) throw std::invalid_argument("set_state: size != R*3N");
    std::vector<GReal> buf(m.size());
    for (int r = 0; r < R_; ++r) {
        const double* s = m.data() + size_t(r)*3*N_;
        GReal* b = buf.data() + size_t(r)*3*N_;
        for (int i = 0; i < N_; ++i) {
            double x=s[0*N_+i], y=s[1*N_+i], z=s[2*N_+i];
            double n = std::sqrt(x*x+y*y+z*z); if (n>1e-30){x/=n;y/=n;z/=n;}
            b[0*N_+i]=GReal(x); b[1*N_+i]=GReal(y); b[2*N_+i]=GReal(z);
        }
    }
    mg::memcpy(d_m_, buf.data(), buf.size()*sizeof(GReal), mg::MemcpyKind::H2D);
}

// --- F2: per-replica material parameters -----------------------------------
// Derived coefficients use EXACTLY the pre-F2 host expressions, so a replica
// whose values equal the cfg defaults gets bitwise the old kernel arguments.
// Exchange z bonds: uniform grid 2A/(μ0Ms dz²); layered grid energy-consistent
// flux form (ExchangeField(GPU), Neumann): bond k→k±1 weighs 1/(t_k h_{k±½}),
// h_{k±½} = (t_k + t_{k±1})/2.
void BatchedLLGGPU::upload_params_() {
    std::vector<double> h(size_t(kNP) * size_t(R_));
    std::vector<double> cz(size_t(R_) * 2 * size_t(nz_));
    auto at = [&](int k, int r) -> double& { return h[size_t(k) * size_t(R_) + size_t(r)]; };
    for (int r = 0; r < R_; ++r) {
        const double Ms    = Ms_r_[size_t(r)];
        const double alpha = alpha_r_[size_t(r)];
        const double preM  = 2.0 * double(cfg_.A) / (constants::mu_0 * Ms);
        const TorqueCoeffs stt_k = cfg_.gilbert_form
            ? gilbert_to_ll_mxmxv(Real{1}, -Real(cfg_.beta), Real(alpha))
            : TorqueCoeffs{Real{1}, -Real(cfg_.beta)};
        at(P_PREX, r)  = preM / (dx_*dx_);
        at(P_PREY, r)  = preM / (dy_*dy_);
        at(P_TWOK, r)  = 2.0 * K1_r_[size_t(r)] / (constants::mu_0 * Ms);
        at(P_EX, r)    = easy_r_[size_t(r)*3 + 0];
        at(P_EY, r)    = easy_r_[size_t(r)*3 + 1];
        at(P_EZ, r)    = easy_r_[size_t(r)*3 + 2];
        at(P_MS, r)    = Ms;
        at(P_ALPHA, r) = alpha;
        at(P_GP, r)    = constants::gamma_0 * constants::mu_0 / (1.0 + alpha*alpha);
        at(P_G0H, r)   = constants::gamma_0 * constants::hbar /
                         (constants::e_charge * Ms * d_r_[size_t(r)]);
        at(P_K1, r)    = double(stt_k.c1);
        at(P_K2, r)    = double(stt_k.c2);
        double* c = cz.data() + size_t(r) * 2 * size_t(nz_);
        for (int k = 0; k < nz_; ++k) {
            if (grid_.is_uniform_z()) {
                const double dz = grid_.dz();
                c[size_t(k)] = c[size_t(nz_ + k)] = preM / (dz*dz);
            } else {
                const double tk = grid_.dz(k);
                const double tp = (k + 1 < nz_) ? grid_.dz(k + 1) : tk;   // unused at the top (Neumann)
                const double tm = (k > 0)       ? grid_.dz(k - 1) : tk;   // unused at the bottom
                c[size_t(k)]       = preM / (tk * 0.5 * (tk + tp));
                c[size_t(nz_ + k)] = preM / (tk * 0.5 * (tk + tm));
            }
        }
    }
    Ms_uniform_ = true;
    for (int r = 1; r < R_; ++r) if (Ms_r_[size_t(r)] != Ms_r_[0]) { Ms_uniform_ = false; break; }
    if (!Ms_uniform_ && !d_mMs_) d_mMs_ = mg::malloc(size_t(R_) * 3 * size_t(N_) * sizeof(GReal));
    mg::memcpy(d_prm_, h.data(), h.size() * sizeof(double), mg::MemcpyKind::H2D);
    mg::memcpy(d_cz_,  cz.data(), cz.size() * sizeof(double), mg::MemcpyKind::H2D);
}

void BatchedLLGGPU::check_len_(const std::vector<double>& v, const char* who) const {
    if (int(v.size()) != R_)
        throw std::invalid_argument(std::string("BatchedLLGGPU::") + who + ": size != R");
}

void BatchedLLGGPU::set_Ms(const std::vector<double>& v) {
    check_len_(v, "set_Ms");
    for (double x : v) if (!(x > 0.0)) throw std::invalid_argument("BatchedLLGGPU::set_Ms: Ms must be > 0");
    Ms_r_ = v; upload_params_();
}
void BatchedLLGGPU::set_K1(const std::vector<double>& v) {
    check_len_(v, "set_K1");
    for (double x : v) if (!std::isfinite(x)) throw std::invalid_argument("BatchedLLGGPU::set_K1: non-finite K1");
    K1_r_ = v; upload_params_();
}
void BatchedLLGGPU::set_alpha(const std::vector<double>& v) {
    check_len_(v, "set_alpha");
    for (double x : v) if (!(x >= 0.0)) throw std::invalid_argument("BatchedLLGGPU::set_alpha: alpha must be >= 0");
    alpha_r_ = v; upload_params_();
}
void BatchedLLGGPU::set_d_free(const std::vector<double>& v) {
    check_len_(v, "set_d_free");
    for (double x : v) if (!(x > 0.0)) throw std::invalid_argument("BatchedLLGGPU::set_d_free: d_free must be > 0");
    d_r_ = v; upload_params_();
}
void BatchedLLGGPU::set_easy_axis(const std::vector<double>& e) {
    if (int(e.size()) != R_ * 3)
        throw std::invalid_argument("BatchedLLGGPU::set_easy_axis: size != R*3");
    std::vector<double> n(e.size());
    for (int r = 0; r < R_; ++r) {
        Vec3 u{e[size_t(r)*3+0], e[size_t(r)*3+1], e[size_t(r)*3+2]};
        const Real en = std::sqrt(u.dot(u));
        if (!(en > Real{1e-30}))
            throw std::invalid_argument("BatchedLLGGPU::set_easy_axis: zero-length axis");
        u = u / en;   // same normalisation as the constructor
        n[size_t(r)*3+0] = u.x; n[size_t(r)*3+1] = u.y; n[size_t(r)*3+2] = u.z;
    }
    easy_r_ = n; upload_params_();
}

// Demag accumulate for state `mm`: uniform Ms → the pre-F2 scalar call
// (bitwise); heterogeneous Ms → H += −N·(Ms_r m_r) via the Ms-scaled scratch.
static inline void demag_add_(BatchedDemagGPU* demag, const GReal* mm, GReal* H,
                              bool uniform, double Ms0, GReal* scratch,
                              const double* prm, int R, long N3) {
    if (uniform) { demag->accumulate_add(mm, H, Ms0, nullptr); return; }
    GPU_LAUNCH(scale_ms_kernel, nblocks(long(R) * N3), TPB, 0, 0, scratch, mm, prm, R, N3);
    demag->accumulate_add(scratch, H, 1.0, nullptr);
}

void BatchedLLGGPU::substep_(unsigned long long noise_offset) {
    const long N = N_;
    const long RN = long(R_) * N;
    const long RN3 = long(R_) * 3 * N;
    const double* czr = static_cast<const double*>(d_cz_);
    const double* Vk = static_cast<const double*>(d_V_);
    const double* prm = static_cast<const double*>(d_prm_);
    const long nxy = long(nx_) * ny_;
    const double lam2 = double(cfg_.Lambda) * double(cfg_.Lambda);
    const double dt = double(dt_);

    GReal* m  = static_cast<GReal*>(d_m_);
    GReal* m0 = static_cast<GReal*>(d_m0_);
    GReal* H  = static_cast<GReal*>(d_H_);
    GReal* w1 = static_cast<GReal*>(d_w1_);
    GReal* w2 = static_cast<GReal*>(d_w2_);
    GReal* mMs = static_cast<GReal*>(d_mMs_);
    const double* J = static_cast<const double*>(d_J_);
    const double* T = static_cast<const double*>(d_T_);
    const double Ms0 = Ms_r_[0];

    mg::memcpy(m0, m, RN3*sizeof(GReal), mg::MemcpyKind::D2D);
    // predictor
    GPU_LAUNCH(field_kernel, nblocks(RN), TPB, 0, 0, H, m0, R_, nx_, ny_, nz_, prm, czr,
        cfg_.H_ext.x, cfg_.H_ext.y, cfg_.H_ext.z);
    if (demag_) demag_add_(demag_, m0, H, Ms_uniform_, Ms0, mMs, prm, R_, 3 * N);
    GPU_LAUNCH(thermal_kernel, nblocks(RN), TPB, 0, 0, H, T, R_, N, prm, Vk, nxy, dt, seed_, noise_offset, rng_off_);
    GPU_LAUNCH(omega_kernel, nblocks(RN), TPB, 0, 0, w1, m0, H, J, R_, N, prm,
        double(cfg_.P), lam2, cfg_.p.x, cfg_.p.y, cfg_.p.z);
    GPU_LAUNCH(rotate_kernel, nblocks(RN), TPB, 0, 0, m, m0, w1, R_, N, dt);
    // corrector (same noise realisation)
    GPU_LAUNCH(field_kernel, nblocks(RN), TPB, 0, 0, H, m, R_, nx_, ny_, nz_, prm, czr,
        cfg_.H_ext.x, cfg_.H_ext.y, cfg_.H_ext.z);
    if (demag_) demag_add_(demag_, m, H, Ms_uniform_, Ms0, mMs, prm, R_, 3 * N);
    GPU_LAUNCH(thermal_kernel, nblocks(RN), TPB, 0, 0, H, T, R_, N, prm, Vk, nxy, dt, seed_, noise_offset, rng_off_);
    GPU_LAUNCH(omega_kernel, nblocks(RN), TPB, 0, 0, w2, m, H, J, R_, N, prm,
        double(cfg_.P), lam2, cfg_.p.x, cfg_.p.y, cfg_.p.z);
    GPU_LAUNCH(avg_kernel, nblocks(RN3), TPB, 0, 0, w1, w1, w2, RN3);
    GPU_LAUNCH(rotate_kernel, nblocks(RN), TPB, 0, 0, m, m0, w1, R_, N, dt);
    mg::check_last("batched_llg substep");
}

void BatchedLLGGPU::run(int n_steps) {
    for (int s = 0; s < n_steps; ++s) {
        substep_((unsigned long long)step_index_ * gpu::kPhiloxStepStride);
        ++step_index_;
    }
    mg::device_sync();
}

std::vector<double> BatchedLLGGPU::get_state() const {
    std::vector<GReal> buf(size_t(R_) * 3 * N_);
    mg::memcpy(buf.data(), d_m_, buf.size()*sizeof(GReal), mg::MemcpyKind::D2H);
    return std::vector<double>(buf.begin(), buf.end());
}

std::vector<double> BatchedLLGGPU::get_avg_m() const {
    std::vector<double> s = get_state();
    std::vector<double> avg(size_t(R_) * 3, 0.0);
    for (int r = 0; r < R_; ++r) {
        const double* b = s.data() + size_t(r)*3*N_;
        double sx=0, sy=0, sz=0;
        if (wlayer_.empty()) {
            for (int i = 0; i < N_; ++i) { sx+=b[0*N_+i]; sy+=b[1*N_+i]; sz+=b[2*N_+i]; }
            avg[r*3+0]=sx/N_; avg[r*3+1]=sy/N_; avg[r*3+2]=sz/N_;
        } else {
            // Layered grid: volume (thickness) weighted, as mean_magnetization.
            const int nxy = nx_ * ny_;
            for (int i = 0; i < N_; ++i) {
                const double w = wlayer_[size_t(i / nxy)];
                sx+=w*b[0*N_+i]; sy+=w*b[1*N_+i]; sz+=w*b[2*N_+i];
            }
            avg[r*3+0]=sx/nxy; avg[r*3+1]=sy/nxy; avg[r*3+2]=sz/nxy;
        }
    }
    return avg;
}

}  // namespace micromag

#endif // MICROMAG_CUDA
