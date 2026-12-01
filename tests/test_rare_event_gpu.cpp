// test_rare_event_gpu.cpp — F1: replica branching primitives of
// BatchedMacrospinGPU (resample / weights / RNG stream ids) used by the
// rare-event drivers in micromag.rare_event (splitting, weighted ensemble).
//
// (a) identity resample (src[r] = r) is a bitwise no-op for the trajectory
// (b) a clone keeps the parent's state, J, T and F2 coefficients exactly; the
//     slot that continues its own trajectory keeps its Philox stream (bitwise
//     equal to the unbranched run), every clone gets a FRESH stream (the
//     clones decorrelate from the parent and from each other)
// (c) no stream reuse: per-slot stream ids only increase, by exactly one for
//     every slot with src[r] != r; distinct (slot, id) <-> distinct subsequence
// (d) weights travel with resample(); emptied slots are inactive with w = 0
// (e) same seed + same resample sequence -> bitwise identical ensembles
// (f) argument validation
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

#include "micromag/batched_macrospin_gpu.hpp"

using namespace micromag;

namespace {

BatchedMacrospinConfig cfg() {
    BatchedMacrospinConfig c;
    c.Ms = 580e3; c.alpha = 0.02; c.V = 1e-24; c.K1 = 0.5e6;
    c.easy = {0, 0, 1}; c.p = {0, 0, 1};
    c.d_free = 10e-9; c.P = 0.5; c.Lambda = 1.0; c.beta = 0.0;
    return c;
}

std::vector<double> slot(const std::vector<double>& m, int r) {
    return {m[size_t(r)*3], m[size_t(r)*3+1], m[size_t(r)*3+2]};
}

}  // namespace

TEST_CASE("F1 resample: identity is a bitwise no-op", "[gpu][batched][rare_event]") {
    const int R = 64;
    BatchedMacrospinGPU a(R, cfg(), 1e-13, 7u), b(R, cfg(), 1e-13, 7u);
    std::vector<double> J(R, 1.5e11), T(R, 300.0);
    a.set_J(J); a.set_T(T); b.set_J(J); b.set_T(T);
    a.run(300); b.run(300);
    std::vector<int> id(R); std::iota(id.begin(), id.end(), 0);
    b.resample(id, std::vector<double>(R, 1.0));
    a.run(300); b.run(300);
    REQUIRE(a.get_state() == b.get_state());
    REQUIRE(b.get_rng_ids() == std::vector<unsigned>(R, 0u));
}

TEST_CASE("F1 resample: clones copy the full replica, fresh streams decorrelate",
          "[gpu][batched][rare_event]") {
    const int R = 8;
    BatchedMacrospinGPU ref(R, cfg(), 1e-13, 11u), br(R, cfg(), 1e-13, 11u);
    std::vector<double> J(R), T(R, 300.0);
    for (int r = 0; r < R; ++r) J[size_t(r)] = 1.0e11 + 0.1e11 * r;
    std::vector<double> K(R);
    for (int r = 0; r < R; ++r) K[size_t(r)] = 0.5e6 * (1.0 + 0.01 * r);
    for (auto* e : {&ref, &br}) { e->set_J(J); e->set_T(T); e->set_K1(K); }
    ref.run(500); br.run(500);

    // every slot clones slot 3
    const std::vector<double> m3 = slot(br.get_state(), 3);
    br.resample(std::vector<int>(R, 3), std::vector<double>(R, 1.0 / R));
    const auto st = br.get_state();
    for (int r = 0; r < R; ++r) REQUIRE(slot(st, r) == m3);
    for (int r = 0; r < R; ++r) REQUIRE(br.K1_r()[size_t(r)] == K[3]);
    const auto ids = br.get_rng_ids();
    for (int r = 0; r < R; ++r) REQUIRE(ids[size_t(r)] == (r == 3 ? 0u : 1u));

    // slot 3 continues its own trajectory on its own stream: bitwise == ref
    ref.run(400); br.run(400);
    REQUIRE(slot(br.get_state(), 3) == slot(ref.get_state(), 3));

    // the clones carry J[3] and K[3]: with T = 0 they would stay identical to
    // slot 3; at T > 0 the fresh streams make them all different
    const auto s2 = br.get_state();
    std::set<double> mz;
    for (int r = 0; r < R; ++r) mz.insert(s2[size_t(r)*3+2]);
    REQUIRE(int(mz.size()) == R);

    // T = 0 check of the J/K/F2 copy: deterministic dynamics of all clones
    // coincide bitwise
    BatchedMacrospinGPU d(R, cfg(), 1e-13, 3u);
    d.set_J(J); d.set_K1(K);
    std::vector<double> tilt(size_t(R) * 3);
    for (int r = 0; r < R; ++r) {
        const double th = 0.05 + 0.01 * r;
        tilt[size_t(r)*3] = std::sin(th); tilt[size_t(r)*3+2] = std::cos(th);
    }
    d.set_state(tilt);
    d.resample(std::vector<int>(R, 5), std::vector<double>(R, 1.0));
    d.run(2000);
    const auto sd = d.get_state();
    for (int r = 0; r < R; ++r) REQUIRE(slot(sd, r) == slot(sd, 5));
}

TEST_CASE("F1 resample: stream ids only increase, no subsequence reuse",
          "[gpu][batched][rare_event]") {
    const int R = 32;
    BatchedMacrospinGPU e(R, cfg(), 1e-13, 5u);
    e.set_J(std::vector<double>(R, 2e11)); e.set_T(std::vector<double>(R, 300.0));
    std::vector<unsigned> prev = e.get_rng_ids();
    // record every (slot, id) stream that has ever been active
    std::set<unsigned long long> used;
    for (int r = 0; r < R; ++r) used.insert((unsigned long long)r + prev[size_t(r)] * (unsigned long long)R);
    unsigned lcg = 12345u;
    for (int round = 0; round < 50; ++round) {
        e.run(20);
        std::vector<int> src(R);
        for (int r = 0; r < R; ++r) {
            lcg = lcg * 1664525u + 1013904223u;
            const unsigned u = (lcg >> 8) % 4u;
            src[size_t(r)] = (u == 0) ? r : (u == 3 ? -1 : int((lcg >> 12) % unsigned(R)));
        }
        e.resample(src, std::vector<double>(R, 0.5));
        const auto ids = e.get_rng_ids();
        for (int r = 0; r < R; ++r) {
            const unsigned expect = prev[size_t(r)] + (src[size_t(r)] == r ? 0u : 1u);
            REQUIRE(ids[size_t(r)] == expect);
            if (src[size_t(r)] != r) {
                const unsigned long long sub = (unsigned long long)r + ids[size_t(r)] * (unsigned long long)R;
                REQUIRE(used.count(sub) == 0);   // never drawn before
                used.insert(sub);
            }
        }
        prev = ids;
        // revive emptied slots by cloning slot of an active one (keeps test running)
        const auto act = e.get_active();
        std::vector<int> src2(R);
        int a0 = -1;
        for (int r = 0; r < R; ++r) if (act[size_t(r)]) { a0 = r; break; }
        REQUIRE(a0 >= 0);
        for (int r = 0; r < R; ++r) src2[size_t(r)] = act[size_t(r)] ? r : a0;
        e.resample(src2, std::vector<double>(R, 1.0));
        const auto ids2 = e.get_rng_ids();
        for (int r = 0; r < R; ++r) {
            if (src2[size_t(r)] != r) {
                const unsigned long long sub = (unsigned long long)r + ids2[size_t(r)] * (unsigned long long)R;
                REQUIRE(used.count(sub) == 0);
                used.insert(sub);
            }
        }
        prev = ids2;
    }
}

TEST_CASE("F1 resample: weights travel, emptied slots are inactive",
          "[gpu][batched][rare_event]") {
    const int R = 6;
    BatchedMacrospinGPU e(R, cfg(), 1e-13, 9u);
    std::vector<double> w = {0.1, 0.2, 0.3, 0.15, 0.05, 0.2};
    e.set_weights(w);
    REQUIRE(e.weights() == w);
    // split slot 2 into slots 2 and 4 (w/2 each), kill slot 5, keep the rest
    std::vector<int> src = {0, 1, 2, 3, 2, -1};
    std::vector<double> nw = {0.1, 0.2, 0.15, 0.15, 0.15, 0.123};
    e.resample(src, nw);
    const auto& ww = e.weights();
    REQUIRE(ww[2] == 0.15); REQUIRE(ww[4] == 0.15);
    REQUIRE(ww[5] == 0.0);                       // emptied -> weight 0
    const auto act = e.get_active();
    const auto rsn = e.get_reason();
    REQUIRE(act[5] == 0); REQUIRE(rsn[5] == 3);
    REQUIRE(e.num_active() == R - 1);
    // an emptied slot is frozen
    const auto before = slot(e.get_state(), 5);
    e.set_T(std::vector<double>(R, 300.0)); e.set_J(std::vector<double>(R, 1e11));
    e.run(100);
    REQUIRE(slot(e.get_state(), 5) == before);
}

TEST_CASE("F1 resample: same seed + same resample sequence is reproducible",
          "[gpu][batched][rare_event]") {
    const int R = 128;
    auto go = [&]() {
        BatchedMacrospinGPU e(R, cfg(), 1e-13, 2024u);
        e.set_J(std::vector<double>(R, 2.2e11)); e.set_T(std::vector<double>(R, 300.0));
        for (int k = 0; k < 10; ++k) {
            e.run(100);
            const auto mz = e.get_mz();
            // deterministic, state-dependent rule: the 16 highest-mz slots are
            // cloned over the 16 lowest
            std::vector<int> ord(R); std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return mz[size_t(a)] < mz[size_t(b)]; });
            std::vector<int> src(R); std::iota(src.begin(), src.end(), 0);
            for (int j = 0; j < 16; ++j) src[size_t(ord[size_t(j)])] = ord[size_t(R - 1 - j)];
            e.resample(src, std::vector<double>(R, 1.0));
        }
        e.run(100);
        return e.get_state();
    };
    REQUIRE(go() == go());
}

TEST_CASE("F1 resample: argument validation", "[gpu][batched][rare_event]") {
    const int R = 4;
    BatchedMacrospinGPU e(R, cfg(), 1e-13, 1u);
    REQUIRE_THROWS_AS(e.resample({0, 1, 2}, {1, 1, 1, 1}), std::invalid_argument);
    REQUIRE_THROWS_AS(e.resample({0, 1, 2, 4}, {1, 1, 1, 1}), std::invalid_argument);
    REQUIRE_THROWS_AS(e.resample({0, 1, 2, -2}, {1, 1, 1, 1}), std::invalid_argument);
    REQUIRE_THROWS_AS(e.resample({0, 1, 2, 3}, {1, 1, -1, 1}), std::invalid_argument);
    REQUIRE_THROWS_AS(e.resample({0, 1, 2, 3}, {1, 1, NAN, 1}), std::invalid_argument);
    REQUIRE_THROWS_AS(e.set_weights({1, 1}), std::invalid_argument);
    REQUIRE_THROWS_AS(e.set_weights({1, 1, 1, -0.5}), std::invalid_argument);
}
