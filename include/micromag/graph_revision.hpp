#pragma once
// graph_revision.hpp -- revision numbers for CUDA-graph staleness tests.
//
// A captured CUDA graph bakes kernel arguments (parameter values and device
// pointers) at capture time. Every object whose state ends up in those
// arguments carries a revision drawn from one process-wide counter: a fresh
// value at construction and again at every change. Two objects therefore never
// share a revision, so comparing revisions detects both a changed parameter
// and a different object passed to the same integrator.

#include <atomic>

namespace micromag {

inline unsigned long long next_graph_revision() {
    static std::atomic<unsigned long long> counter{0};
    return ++counter;
}

// Combines revisions into one number. Revisions are small consecutive integers,
// so a plain XOR step collides at once ((2,3) and (4,5) both give 1); `a` is
// therefore scrambled (splitmix64) before `b` enters.
inline unsigned long long mix_graph_revision(unsigned long long a,
                                             unsigned long long b) {
    auto scramble = [](unsigned long long x) {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    };
    return scramble(scramble(a) ^ b);
}

}  // namespace micromag
