#pragma once
// gpu_stream_pool.hpp — process-wide pool of CUDA streams for GPU solvers.
//
// Why: every GPU solver (GPUMagState-based integrators, RelaxGPU,
// MinimizeGPU, MinimizeBBGPU) calls field.set_stream(solver_stream) so the
// whole step runs on one stream. The fields keep that handle after the solver
// is gone. If the solver destroyed its stream, a later host-side call on the
// field (energy(), accumulate() — e.g. mx3 tableadd(E_total) after relax())
// used a dead handle: "CUDA: invalid resource handle", or an access violation
// when the handle's memory had been reused (seen 2/3 runs on a 111k-cell grid).
//
// Solvers therefore take their stream from this pool and give it back instead
// of destroying it. A returned stream is synchronised and reused by the next
// solver; pooled streams are never destroyed, so a handle a field still holds
// always names a live stream. The pool holds at most as many streams as were
// ever alive at the same time.
//
// Thread-safe. Only available in CUDA builds.

#ifdef MICROMAG_CUDA

namespace micromag {

// Returns a live cudaStream_t (as void*), reused from the pool when possible.
void* acquire_solver_stream();

// Synchronises `s` and returns it to the pool. nullptr is ignored.
void release_solver_stream(void* s);

}  // namespace micromag

#endif  // MICROMAG_CUDA
