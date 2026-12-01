#include "micromag/fftw_plan_handle.hpp"

#include <fftw3.h>

#include <thread>

namespace micromag {

void FFTWPlan::reset() noexcept {
    if (p_) {
        fftw_destroy_plan(reinterpret_cast<fftw_plan>(p_));
        p_ = nullptr;
    }
}

void fftw_threads_setup() {
    static bool s_inited = false;
    if (!s_inited) { fftw_init_threads(); s_inited = true; }
    fftw_plan_with_nthreads(static_cast<int>(std::thread::hardware_concurrency()));
}

}  // namespace micromag
