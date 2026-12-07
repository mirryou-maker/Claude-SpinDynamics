"""F1: rare-event drivers (micromag.rare_event).

CPU part (always runs): the weighted-ensemble resampling step and both drivers
on a numpy mock engine that implements the same branching primitives as
BatchedMacrospinGPU -- exact weight conservation, group isolation, the
unbiasedness identity E[sum of child weights of a parent] = parent weight, and
estimator agreement with plain MC on a toy Markov chain.
GPU part (skipped without CUDA): same-seed reproducibility, full slot
occupancy and a loose physics sanity check against the FP reference value.
"""
import numpy as np
import pytest

import micromag as mm
from micromag import rare_event as rev


class MockEngine:
    """m_z performs a reflected Gaussian random walk with drift toward -1."""

    def __init__(self, R, seed, drift=-0.02, sigma=0.05):
        self.R = R
        self.mz = np.ones(R)
        self.w = np.ones(R)
        self.act = np.ones(R, int)
        self.rng = np.random.default_rng(seed)
        self.drift, self.sigma = drift, sigma

    def run(self, n):
        for _ in range(n):
            x = self.mz + self.drift + self.sigma * self.rng.standard_normal(self.R)
            x = np.where(x > 1, 2 - x, x)
            x = np.where(x < -1, -2 - x, x)
            self.mz = np.where(self.act == 1, x, self.mz)

    def get_mz(self): return list(self.mz)
    def get_weights(self): return list(self.w)
    def set_weights(self, w): self.w = np.asarray(w, float).copy()
    def get_active(self): return list(self.act)

    def resample(self, src, w):
        src = np.asarray(src)
        keep = src >= 0
        s = np.where(keep, src, np.arange(self.R))
        self.mz = self.mz[s]
        self.act = np.where(keep, self.act[s], 0)
        self.w = np.where(keep, np.asarray(w, float), 0.0)


def test_we_resample_conserves_and_isolates_groups():
    rng = np.random.default_rng(0)
    G, Rg = 7, 50
    R = G * Rg
    mz = 1 - rng.random(R) ** 4 * 2
    w = rng.random(R) * 1e-3
    grp = np.arange(R) // Rg
    edges = rev.default_edges()
    src, nw, _ = rev._we_resample(mz, w, grp, G, Rg, edges, rng)
    assert np.all(src >= 0)
    assert np.all(grp[src] == grp)                      # no child leaves its group
    np.testing.assert_allclose(np.bincount(grp, nw), np.bincount(grp, w), rtol=1e-12)
    # every occupied bin keeps its weight exactly
    b = np.searchsorted(edges, np.clip(1 - mz, 0, 2), side="right") - 1
    key = grp * 100 + b
    np.testing.assert_allclose(np.bincount(key[src], nw, minlength=G * 100),
                               np.bincount(key, w, minlength=G * 100), rtol=1e-12, atol=1e-300)


def test_we_resample_is_unbiased_per_parent():
    rng = np.random.default_rng(1)
    G, Rg = 1, 20
    mz = np.r_[np.full(10, 0.999), np.linspace(-0.9, 0.5, 10)]
    w = np.r_[np.geomspace(1e-6, 1e-2, 10), np.full(10, 0.05)]
    grp = np.zeros(Rg, int)
    acc = np.zeros(Rg)
    n = 20000
    for _ in range(n):
        src, nw, _ = rev._we_resample(mz, w, grp, G, Rg, rev.default_edges(), rng)
        acc += np.bincount(src, nw, minlength=Rg)
    est = acc / n
    # systematic resampling: E[children weight of i] = w_i exactly. The number
    # of children of i takes two adjacent values, so per draw the child weight
    # has std <= (W_bin/n_bin)/2 <= W_bin/2; 5-sigma bound per parent.
    b = np.searchsorted(rev.default_edges(), np.clip(1 - mz, 0, 2), side="right") - 1
    Wb = np.bincount(b, w)[b]
    assert np.all(np.abs(est - w) < 5 * 0.5 * Wb / np.sqrt(n))
    assert abs(est.sum() - w.sum()) < 1e-12


@pytest.mark.parametrize("method", ["we", "roy"])
def test_drivers_on_mock_agree_with_direct_mc(method):
    T = 60
    ts = np.array([20, 40, 60]) * 1.0
    # direct MC reference: 4e5 walkers
    ref = MockEngine(400000, 7)
    ref.run(T // 3); p1 = np.mean(ref.mz > -0.5)
    ref.run(T // 3); p2 = np.mean(ref.mz > -0.5)
    ref.run(T // 3); p3 = np.mean(ref.mz > -0.5)
    pref = np.array([p1, p2, p3])
    G, Rg = 64, 128
    e = MockEngine(G * Rg, 11)
    if method == "we":
        r = rev.weighted_ensemble(e, G, ts, 1.0, 5.0, x_thr=-0.5, seed=3)
        assert r.occupancy.min() == 1.0
        np.testing.assert_allclose(r.weight_sum, 1.0, rtol=1e-12)
    else:
        r = rev.fixed_threshold_splitting(e, G, ts, 1.0, 5.0, mz_split=0.5, mz_kill=-0.999,
                                          x_thr=-0.5, seed=3)
        np.testing.assert_allclose(r.weight_sum, 1.0, rtol=1e-12)
    lo, hi = r.ci(0.999)
    se_ref = np.sqrt(pref * (1 - pref) / 400000)
    assert np.all(lo - 4 * se_ref <= pref) and np.all(pref <= hi + 4 * se_ref), (r.mean(), pref)


def test_setup_validation():
    e = MockEngine(10, 0)
    with pytest.raises(ValueError):
        rev.weighted_ensemble(e, 3, [1.0], 1.0, 1.0)           # R % G
    with pytest.raises(ValueError):
        rev.weighted_ensemble(e, 2, [1.5], 1.0, 1.0)           # t not multiple of tau


gpu = pytest.mark.skipif(not getattr(mm, "cuda_available", lambda: False)()
                         or not hasattr(mm, "BatchedMacrospinGPU"),
                         reason="GPU build required")


def _engine(R, seed, i=2.0):
    c = mm.BatchedMacrospinConfig()
    c.Ms, c.alpha, c.V, c.K1 = 580e3, 0.02, 1e-24, 0.5e6
    c.easy = mm.Vec3(0, 0, 1); c.p = mm.Vec3(0, 0, 1)
    c.d_free, c.P, c.Lambda, c.beta = 10e-9, 0.5, 1.0, 0.0
    hbar, e, mu0 = 1.054571817e-34, 1.602176634e-19, 4e-7 * np.pi
    Jc0 = 0.02 * mu0 * (2 * 0.5e6 / (mu0 * 580e3)) * e * 580e3 * 10e-9 / (hbar * 0.25)
    b = mm.BatchedMacrospinGPU(R, c, 1e-13, seed)
    b.set_J([i * Jc0] * R); b.set_T([300.0] * R)
    return b


@gpu
def test_gpu_we_reproducible_full_occupancy_and_sane():
    ts = np.array([0.5, 1.0]) * 1e-9
    r1 = rev.weighted_ensemble(_engine(32 * 128, 9), 32, ts, 1e-13, 25e-12, seed=4)
    r2 = rev.weighted_ensemble(_engine(32 * 128, 9), 32, ts, 1e-13, 25e-12, seed=4)
    assert np.array_equal(r1.wer, r2.wer)                    # bitwise reproducible
    assert r1.occupancy.min() == 1.0
    np.testing.assert_allclose(r1.weight_sum, 1.0, rtol=1e-12)
    # FP reference (benchmarks/wer_splitting): WER(1 ns, i=2) = 1.62e-3
    assert 1.62e-3 / 1.6 < r1.mean()[1] < 1.62e-3 * 1.6


@gpu
def test_gpu_roy_conserves_weight():
    ts = np.array([0.75]) * 1e-9
    r = rev.fixed_threshold_splitting(_engine(16 * 128, 5), 16, ts, 1e-13, 25e-12, seed=2)
    np.testing.assert_allclose(r.weight_sum, 1.0, rtol=1e-12)
    assert 0 < r.occupancy.min() <= 1.0
