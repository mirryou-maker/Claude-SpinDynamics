#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include "micromag/solver.hpp"
#include "micromag/relax_stability.hpp"
#include "micromag/material_field.hpp"
#include "micromag/types.hpp"

namespace micromag {

// ---------------------------------------------------------------------------
// max_torque
// ---------------------------------------------------------------------------

Real max_torque(const VectorField3D& m,
                const Material& mat,
                const EffectiveFieldSum& heff) {
    VectorField3D H(m.grid());
    heff.compute(m, mat, H);

    Real max_t = 0.0;
    for (Index i = 0; i < m.size(); ++i) {
        Vec3 t = m[i].cross(H[i]);
        Real t2 = t.dot(t);
        if (t2 > max_t) max_t = t2;
    }
    return std::sqrt(max_t);
}

// ---------------------------------------------------------------------------
// Internal: damping-only LLG torque  dm/dt = -γ'αμ₀ m×(m×H)
// ---------------------------------------------------------------------------

namespace {

inline Vec3 damping_torque(Vec3 m, Vec3 H, Real alpha) noexcept {
    // dm/dt = -γ'αμ₀ m×(m×H)
    const Real gp = constants::gamma_0 * constants::mu_0 / (1.0 + alpha * alpha);
    Vec3 mxH  = m.cross(H);
    Vec3 mxmxH = m.cross(mxH);
    return mxmxH * (-gp * alpha);
}

// Single Euler step in the damping-only direction
void relax_step(VectorField3D& m, const VectorField3D& H,
                Real alpha, Real dt,
                const MaterialField3D* matf) {
    for (Index i = 0; i < m.size(); ++i) {
        Real a = matf ? matf->alpha(i) : alpha;
        m[i] += damping_torque(m[i], H[i], a) * dt;
    }
    m.normalize();
}

}  // namespace

// ---------------------------------------------------------------------------
// relax()
// ---------------------------------------------------------------------------

int relax(VectorField3D& m,
          const Material& mat,
          const EffectiveFieldSum& heff,
          RelaxOptions opts,
          const MaterialField3D* matf,
          const SpinTorqueSum*   stt) {
    VectorField3D H(m.grid());

    const Real alpha = opts.alpha_relax;
    const Real dt    = opts.limit_dt
        ? static_cast<Real>(std::min(static_cast<double>(opts.dt),
                                     relax_stable_dt(m.grid(), mat, alpha)))
        : opts.dt;

    for (int step = 0; step < opts.max_steps; ++step) {
        heff.compute(m, mat, H);

        // Check convergence: max |m × H|
        Real max_t = 0.0;
        for (Index i = 0; i < m.size(); ++i) {
            Vec3 t = m[i].cross(H[i]);
            Real t2 = t.dot(t);
            if (t2 > max_t) max_t = t2;
        }
        if (std::sqrt(max_t) < opts.threshold)
            return step;

        // STT contribution (if any) — add to effective H via dm approximation
        // Note: STT is added as a correction to the effective "force" field
        // For relax we still use pure damping torque direction; STT is omitted
        // as mumax3 Relax() does not apply STT.
        (void)stt;

        relax_step(m, H, alpha, dt, matf);
    }

    if (opts.throw_on_max_steps)
        throw std::runtime_error(
            "relax(): max_steps reached without convergence — "
            "try increasing max_steps or threshold");
    return opts.max_steps;
}

// ---------------------------------------------------------------------------
// minimize()  — steepest-descent with simple backtracking line search
// ---------------------------------------------------------------------------

int minimize(VectorField3D& m,
             const Material& mat,
             const EffectiveFieldSum& heff,
             MinimizeOptions opts,
             const MaterialField3D* matf) {
    VectorField3D H(m.grid());
    VectorField3D m_trial(m.grid());

    Real dt = opts.dt_init;
    const Real alpha = 1.0;   // pure damping direction

    for (int step = 0; step < opts.max_steps; ++step) {
        heff.compute(m, mat, H);

        // Check convergence
        Real max_t = 0.0;
        for (Index i = 0; i < m.size(); ++i) {
            Vec3 t = m[i].cross(H[i]);
            Real t2 = t.dot(t);
            if (t2 > max_t) max_t = t2;
        }
        if (std::sqrt(max_t) < opts.threshold)
            return step;

        const Real E0 = heff.total_energy(m, mat);

        // Trial step
        m_trial = m;
        relax_step(m_trial, H, alpha, dt, matf);
        Real E1 = heff.total_energy(m_trial, mat);

        if (E1 < E0) {
            // Accept: use result, grow step slightly
            m = m_trial;
            dt = std::min(opts.dt_max, dt * 1.2);
        } else {
            // Reject: shrink step, retry from same m
            dt *= 0.5;
            if (dt < opts.dt_min) {
                // At minimum step: accept anyway (near a saddle/flat region)
                m = m_trial;
                dt = opts.dt_init;
            }
        }
    }

    if (opts.throw_on_max_steps)
        throw std::runtime_error(
            "minimize(): max_steps reached without convergence");
    return opts.max_steps;
}

// ---------------------------------------------------------------------------
// minimize_bb()  — Barzilai–Borwein steepest descent (mumax3 Minimize())
// See minimize_bb.hpp for the algorithm; MinimizeBBGPU mirrors this exactly.
// ---------------------------------------------------------------------------

namespace {

// k = -m×(m×H); also returns |m×H|² (the reported torque).
inline Vec3 bb_torque(const Vec3& mi, const Vec3& Hi, double& tq2) noexcept {
    const Vec3 mxH = mi.cross(Hi);
    tq2 = mxH.dot(mxH);
    return mi.cross(mxH) * Real{-1};
}

}  // namespace

MinimizeBBResult minimize_bb(VectorField3D& m,
                             const Material& mat,
                             const EffectiveFieldSum& heff,
                             MinimizeBBOptions opts,
                             const MaterialField3D* matf) {
    if (opts.samples < 1)
        throw std::invalid_argument("minimize_bb(): samples must be >= 1");
    if (opts.max_steps < 0)
        throw std::invalid_argument("minimize_bb(): max_steps must be >= 0");
    if (!std::isfinite(static_cast<double>(opts.h_init)))
        throw std::invalid_argument("minimize_bb(): h_init must be finite");

    const Index N = m.size();
    std::vector<unsigned char> active(static_cast<std::size_t>(N), 1);
    if (matf)
        for (Index i = 0; i < N; ++i)
            active[static_cast<std::size_t>(i)] = matf->Ms(i) != Real{0} ? 1 : 0;

    VectorField3D H(m.grid());
    VectorField3D m0(m.grid());
    std::vector<Vec3> k(static_cast<std::size_t>(N)), k0(static_cast<std::size_t>(N));

    MinimizeBBResult res;
    BBStepControl ctrl(opts.samples, opts.stop_max_dm, opts.h_init);

    // Initial torque.
    heff.compute(m, mat, H);
    double tq2max = 0.0;
    for (Index i = 0; i < N; ++i) {
        const auto u = static_cast<std::size_t>(i);
        double tq2 = 0.0;
        k[u] = active[u] ? bb_torque(m[i], H[i], tq2) : Vec3{0, 0, 0};
        if (active[u]) tq2max = std::max(tq2max, tq2);
    }
    res.max_torque = std::sqrt(tq2max);
    res.last_h     = ctrl.h();
    if (opts.wall_clock_s == Real{0}) return res;   // mumax3: zero steps

    const auto t_start = std::chrono::steady_clock::now();

    for (int step = 0; step < opts.max_steps; ++step) {
        const double h = ctrl.h();
        m0 = m;
        k0.swap(k);

        // Cayley update + normalise (inactive cells are not moved).
        for (Index i = 0; i < N; ++i) {
            const auto u = static_cast<std::size_t>(i);
            if (!active[u]) continue;
            const Vec3& a = m0[i];
            const Vec3& t = k0[u];
            const double t2  = h * h * static_cast<double>(t.dot(t));
            const double inv = 1.0 / (4.0 + t2);
            Vec3 r{((4.0 - t2) * a.x + 4.0 * h * t.x) * inv,
                   ((4.0 - t2) * a.y + 4.0 * h * t.y) * inv,
                   ((4.0 - t2) * a.z + 4.0 * h * t.z) * inv};
            const double n = r.norm();
            if (n > 1e-30) r /= n;
            m[i] = r;
        }

        // New field + torque (one field evaluation), BB reductions in double.
        heff.compute(m, mat, H);
        double dmdm = 0, dmdk = 0, dkdk = 0, dm2max = 0;
        tq2max = 0.0;
        for (Index i = 0; i < N; ++i) {
            const auto u = static_cast<std::size_t>(i);
            if (!active[u]) { k[u] = Vec3{0, 0, 0}; continue; }
            double tq2 = 0.0;
            k[u] = bb_torque(m[i], H[i], tq2);
            const Vec3 dm = m[i] - m0[i];
            const Vec3 dk = k0[u] - k[u];          // mumax3 sign
            const double dm2 = dm.dot(dm);
            dmdm += dm2;
            dmdk += dm.dot(dk);
            dkdk += dk.dot(dk);
            dm2max = std::max(dm2max, dm2);
            tq2max = std::max(tq2max, tq2);
        }
        const double max_dm = std::sqrt(dm2max);
        res.max_torque = std::sqrt(tq2max);
        res.steps = step + 1;
        if (opts.record_history)
            res.history.push_back({h, max_dm, dmdm, dmdk, dkdk, res.max_torque});

        if (ctrl.update(step, dmdm, dmdk, dkdk, max_dm)) {
            res.converged = true;
            break;
        }
        if (opts.wall_clock_s > Real{0}) {
            const double el = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start).count();
            if (el >= static_cast<double>(opts.wall_clock_s)) break;
        }
    }

    res.last_max_dm   = ctrl.last_max_dm();
    res.window_max_dm = ctrl.window_max();
    res.last_h        = ctrl.h();
    if (!res.converged && res.steps >= opts.max_steps && opts.throw_on_max_steps)
        throw std::runtime_error(
            "minimize_bb(): max_steps reached without convergence");
    return res;
}

}  // namespace micromag
