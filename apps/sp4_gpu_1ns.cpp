#include "micromag/main_guard.hpp"
// sp4_gpu_1ns.cpp -- SP#4 Field A: GPU RK4IntegratorGPU to 1 ns
//
// Runs the uMAG Standard Problem #4 (Field A) entirely on GPU:
//   - Permalloy 500x125x3 nm, H_ext = (-24.6, 4.3, 0) mT
//   - RK4IntegratorGPU, dt = 5x10^-1^4 s, N = 20 000 steps = 1 ns
//   - Initial state: S-state, relaxed in zero field from (1, 0.1, 0)
//   - Logs <mx>(t) every 50 ps for trajectory analysis
//   - Short CPU run (500 steps) for early-time accuracy check
//
// muMAG submissions: <mx>(1 ns) = -0.9812 .. -0.9863, t_switch 137-140 ps
//
// Usage: .\build\windows-msvc-cuda\bin\Release\sp4_gpu_1ns.exe

#ifdef MICROMAG_CUDA

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>

#include "micromag/demag.hpp"
#include "micromag/demag_gpu.hpp"
#include "micromag/effective_field.hpp"
#include "micromag/exchange.hpp"
#include "micromag/exchange_gpu.hpp"
#include "micromag/field.hpp"
#include "micromag/field_kernels_gpu.hpp"
#include "micromag/grid.hpp"
#include "micromag/integrator.hpp"
#include "micromag/material.hpp"
#include "micromag/relax_gpu.hpp"
#include "micromag/rk4_integrator_gpu.hpp"
#include "micromag/zeeman.hpp"

using namespace micromag;
using Clock = std::chrono::steady_clock;

static double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

static Vec3 mean_m(const VectorField3D& m) {
    Vec3 s{0, 0, 0};
    for (Index i = 0; i < m.size(); ++i) {
        s.x += m[i].x; s.y += m[i].y; s.z += m[i].z;
    }
    const double N = static_cast<double>(m.size());
    return {s.x/N, s.y/N, s.z/N};
}

static int run_main() {
    // SP#4 setup
    StructuredGrid grid(200, 50, 1, 2.5e-9, 2.5e-9, 3.0e-9);
    Material mat = Material::permalloy();
    const Vec3 Hext{-24.6e-3 / constants::mu_0, 4.3e-3 / constants::mu_0, 0.0};  // SP#4 field A: (-24.6, 4.3, 0) mT
    const double dt      = 5e-14;    // 50 fs
    const int    N_total = 20000;    // 1 ns
    const int    N_cpu   = 500;      // early reference (25 ps)
    const int    log_interval = 1000; // log every 50 ps

    VectorField3D m0(grid);
    m0.set_uniform({1.0, 0.1, 0.0});
    m0.normalize();

    // SP#4 starts from the zero-field S-state, not from the uniform state.
    {
        DemagFieldGPU    demag0(grid);
        ExchangeFieldGPU exch0(grid);
        ZeemanFieldGPU   zero(grid, Vec3{0.0, 0.0, 0.0});
        RelaxGPU relax(grid);
        relax.upload(m0);
        relax.run(mat, demag0, exch0, zero);
        relax.download(m0);
        const Vec3 s = mean_m(m0);
        std::cout << "S-state: <m> = (" << s.x << ", " << s.y << ", " << s.z << ")"
                  << (relax.converged() ? "" : "  NOT CONVERGED") << "\n";
    }

    std::cout << "=== SP#4 Field A -- GPU RK4IntegratorGPU ===\n"
              << "Grid    : " << grid.nx() << "x" << grid.ny() << "x" << grid.nz()
              << " (" << grid.size() << " cells)\n"
              << "dt      : " << dt << " s\n"
              << "N_steps : " << N_total << " -> t_sim = " << N_total*dt*1e9 << " ns\n"
              << "muMAG submissions: <mx>(1 ns) = -0.9812 .. -0.9863\n\n";

    // ------------------------------------------------------------------
    // CPU reference -- 500 steps (25 ps) for accuracy cross-check
    // ------------------------------------------------------------------
    std::cout << "--- CPU reference (first " << N_cpu << " steps = "
              << N_cpu*dt*1e12 << " ps) ---\n";
    {
        EffectiveFieldSum heff;
        heff.add(std::make_shared<ExchangeField>());
        heff.add(std::make_shared<DemagField>(grid));
        heff.add(std::make_shared<ZeemanField>(Hext));

        VectorField3D m(grid);
        for (Index i=0; i<grid.size(); ++i) m[i] = m0[i];

        RK4Integrator cpu(dt);
        auto t0 = Clock::now();
        for (int k=0; k<N_cpu; ++k) cpu.step(m, mat, heff);
        double wall = elapsed_s(t0);

        Vec3 avg = mean_m(m);
        std::cout << "  " << N_cpu*dt*1e12 << " ps: <mx>=" << std::setprecision(6)
                  << avg.x << "  wall=" << std::setprecision(2) << wall << " s\n\n";
    }

    // ------------------------------------------------------------------
    // GPU -- full 1 ns with trajectory logging
    // ------------------------------------------------------------------
    std::cout << "--- GPU RK4IntegratorGPU (full " << N_total*dt*1e9 << " ns) ---\n";

    DemagFieldGPU    demag(grid);
    ExchangeFieldGPU exch(grid);
    ZeemanFieldGPU   zeeman(grid, Hext);

    RK4IntegratorGPU gpu(grid, dt);
    gpu.upload(m0);

    // Warm-up
    gpu.step(mat, demag, exch, zeeman);
    gpu.upload(m0);

    // Trajectory log
    VectorField3D m_tmp(grid);
    bool switched = false;
    double t_switch = -1.0;
    double t_prev = 0.0, mx_prev = mean_m(m0).x;
    const int switch_interval = 20;  // 1 ps, only until the first zero crossing

    auto wall_start = Clock::now();

    std::cout << std::fixed;
    std::cout << "  t (ps)   <mx>        <my>       wall (s)\n"
              << "  ------------------------------------------\n";

    for (int k = 1; k <= N_total; ++k) {
        gpu.step(mat, demag, exch, zeeman);

        // Switching time: first zero crossing of <mx>, linear interpolation.
        if (!switched && k % switch_interval == 0) {
            gpu.download(m_tmp);
            const double t_ns = k * dt * 1e9, mx = mean_m(m_tmp).x;
            if (mx < 0) {
                switched = true;
                t_switch = t_prev + (t_ns - t_prev) * mx_prev / (mx_prev - mx);
            }
            t_prev = t_ns; mx_prev = mx;
        }

        if (k % log_interval == 0) {
            gpu.download(m_tmp);
            Vec3 avg = mean_m(m_tmp);
            double wall = elapsed_s(wall_start);

            std::cout << "  " << std::setw(7) << std::setprecision(0)
                      << k * dt * 1e12
                      << "   " << std::setw(10) << std::setprecision(6) << avg.x
                      << "   " << std::setw(8)  << std::setprecision(6) << avg.y
                      << "   " << std::setprecision(2) << wall << "\n";
        }
    }

    cudaDeviceSynchronize();
    const double total_wall = elapsed_s(wall_start);
    gpu.download(m_tmp);
    Vec3 final_avg = mean_m(m_tmp);

    // ------------------------------------------------------------------
    // Results summary
    // ------------------------------------------------------------------
    std::cout << "\n--- Summary ---\n"
              << "  Final <mx> = " << std::setprecision(6) << final_avg.x
              << "  (muMAG submissions -0.9812 .. -0.9863: "
              << ((final_avg.x >= -0.9863 && final_avg.x <= -0.9812) ? "inside" : "outside")
              << ")\n";

    if (switched)
        std::cout << "  t_switch  ~ " << std::setprecision(3) << t_switch
                  << " ns  (muMAG submissions 0.137-0.140 ns)\n";

    std::cout << "\n  Wall time  = " << std::setprecision(2) << total_wall << " s\n"
              << "  Per step   = " << std::setprecision(3)
              << total_wall * 1000.0 / N_total << " ms\n"
              << "  Throughput = " << std::setprecision(1)
              << N_total / total_wall << " steps/s\n";

    return 0;
}


MICROMAG_GUARDED_MAIN(run_main)

#else
#include <iostream>
int main() {
    std::cout << "Rebuild with -DMICROMAG_USE_CUDA=ON\n";
    return 1;
}
#endif
