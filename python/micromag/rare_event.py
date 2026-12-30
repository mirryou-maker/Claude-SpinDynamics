"""Batched rare-event estimation of the STT write-error rate (F1).

Drivers for estimating a small probability
    WER(t) = P( m_z(t) > x_thr )        (bit still unswitched at the pulse end)
with replica branching inside ONE replica-batched GPU engine
(``BatchedMacrospinGPU``). The engine supplies the primitives
(``run``, ``get_mz``, ``resample(src, w)`` = one device gather that clones /
moves / empties replica slots and gives every clone a fresh Philox stream,
``get_weights``, ``get_active``); this module only decides WHICH slots to
clone and carries the statistical weights.

Three estimators, all returning a :class:`WERResult`:

``direct(...)``
    Plain batched Monte Carlo (no branching), the reference in the
    1e-1 ... 1e-3 range.

``fixed_threshold_splitting(...)``
    The prototype of Roy, Pramanik, Register & Banerjee, IEEE Trans. Magn. 52,
    3402106 (2016): at fixed times t_l, every trajectory with m_z > mz_split is
    split into two with half the weight; trajectories with m_z <= mz_kill are
    discontinued and counted as switched (Roy's choice mz_kill = 0). Here the
    population lives in a fixed number of slots: a split needs a free slot
    (taken from discontinued trajectories); when there are more split
    candidates than free slots a uniformly random subset is split. Splitting
    is unbiased; discontinuation at mz_kill > x_thr ignores the probability to
    return from m_z <= mz_kill to m_z > x_thr before t (a small, one-sided
    bias toward lower WER that Roy also accepts). mz_kill must not lie above
    the WER threshold x_thr: a trajectory discontinued at m_z <= mz_kill with
    x_thr < m_z would still count as unswitched at the next output time
    (measured: with mz_kill = 0 and x_thr = -0.5 the estimate is 6-22 % low at
    i = 1.5-3, 2^20-trial MC reference). The benchmarks use mz_kill = x_thr.

``weighted_ensemble(...)``
    Weighted ensemble (Huber & Kim, Biophys. J. 70, 97 (1996)) with fixed
    slot count: every tau the walkers of each group are binned in
    s = 1 - m_z; every occupied bin receives an (almost) equal share of the
    group's slots and is resampled to that many children by systematic
    resampling with child weight W_bin / n_bin. The expected total child weight
    of every parent equals its weight (unbiased for any bin choice, e.g.
    Zhang, Jasnow & Zuckerman, J. Chem. Phys. 132, 054107 (2010); Aristoff,
    ESAIM: M2AN 52, 1219 (2018)), the group weight is conserved exactly, and all slots
    stay occupied (the GPU never idles after branching). One run gives the
    whole WER(t) curve.

Every estimator runs ``G`` independent groups of ``R // G`` slots side by side
in the same engine (resampling never mixes groups; different J per group is
allowed). The groups are i.i.d. replicates: the reported estimate is the mean
over groups and the confidence interval is the Student-t interval of the
group means (``WERResult.ci``).

The decision rules depend only on the present ensemble and on a seeded numpy
Generator, so a run is bitwise reproducible from (engine seed, driver seed).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["WERResult", "direct", "fixed_threshold_splitting",
           "weighted_ensemble", "default_edges", "t_quantile"]


# --------------------------------------------------------------------------
@dataclass
class WERResult:
    t: np.ndarray                 # output times [s]
    wer: np.ndarray               # (G, n_t) per-group estimate
    method: str
    weight_sum: np.ndarray        # (n_resample, G) total weight per group after each resample
    occupancy: np.ndarray         # (n_intervals,) active slots / R during each interval
    replica_steps: int            # sum over intervals of active slots x steps (cost)
    slots_per_group: int
    info: dict = field(default_factory=dict)

    @property
    def G(self) -> int:
        return self.wer.shape[0]

    def mean(self) -> np.ndarray:
        return self.wer.mean(axis=0)

    def sem(self) -> np.ndarray:
        return self.wer.std(axis=0, ddof=1) / np.sqrt(self.G)

    def ci(self, level: float = 0.95):
        """Student-t interval of the mean over the G i.i.d. groups."""
        q = t_quantile(0.5 + level / 2, self.G - 1)
        m, s = self.mean(), self.sem()
        return m - q * s, m + q * s

    def cost_per_group(self) -> float:
        return self.replica_steps / self.G


def t_quantile(p: float, dof: int) -> float:
    try:
        from scipy.stats import t as _t
        return float(_t.ppf(p, dof))
    except Exception:   # pragma: no cover - scipy missing: normal approximation
        from statistics import NormalDist
        return NormalDist().inv_cdf(p)


def default_edges(s_min: float = 1e-7, n_log: int = 30):
    """Bin edges in s = 1 - m_z: one bin [0, s_min), n_log log-spaced bins up to
    s = 1 (m_z = 0) and four bins on the switched side."""
    e = np.concatenate([[0.0], np.logspace(np.log10(s_min), 0.0, n_log + 1)[:],
                        [1.25, 1.5, 1.75, 2.0 + 1e-9]])
    return np.unique(e)


# --------------------------------------------------------------------------
def _setup(engine, G, t_out, dt, tau):
    R = engine.R
    if R % G:
        raise ValueError(f"R={R} not divisible by G={G}")
    Rg = R // G
    n_tau = int(round(tau / dt))
    if n_tau < 1 or abs(n_tau * dt - tau) > 1e-6 * tau:
        raise ValueError("tau must be a positive multiple of dt")
    t_out = np.asarray(t_out, float)
    k_out = np.rint(t_out / tau).astype(int)
    if np.any(np.abs(k_out * tau - t_out) > 1e-6 * tau) or np.any(k_out < 1):
        raise ValueError("every output time must be a positive multiple of tau")
    if np.any(np.diff(k_out) <= 0):
        raise ValueError("t_out must be strictly increasing")
    grp = np.arange(R) // Rg
    w0 = np.full(R, 1.0 / Rg)
    engine.set_weights(list(w0))
    return R, Rg, n_tau, t_out, k_out, grp


def _record(engine, grp, G, x_thr):
    mz = np.asarray(engine.get_mz())
    w = np.asarray(engine.get_weights())
    act = np.asarray(engine.get_active()).astype(bool)
    hit = act & (mz > x_thr)
    return np.bincount(grp[hit], weights=w[hit], minlength=G), mz, w, act


def direct(engine, G, t_out, dt, tau=None, x_thr=-0.5):
    """Plain batched MC. tau only sets the output cadence (default: gcd-ish = first t_out)."""
    tau = t_out[0] if tau is None else tau
    R, Rg, n_tau, t_out, k_out, grp = _setup(engine, G, t_out, dt, tau)
    wer = np.zeros((G, len(t_out)))
    j = 0
    for k in range(1, k_out[-1] + 1):
        engine.run(n_tau)
        if k == k_out[j]:
            wer[:, j] = _record(engine, grp, G, x_thr)[0]
            j += 1
    nint = k_out[-1]
    return WERResult(t_out, wer, "direct", np.zeros((0, G)), np.ones(nint),
                     int(R) * n_tau * nint, Rg, dict(x_thr=x_thr, dt=dt))


# --------------------------------------------------------------------------
def fixed_threshold_splitting(engine, G, t_out, dt, tau, mz_split=0.95, mz_kill=0.0,
                              x_thr=-0.5, seed=0):
    """Roy et al. (2016) fixed-threshold time-interval splitting in fixed slots."""
    rng = np.random.default_rng(seed)
    R, Rg, n_tau, t_out, k_out, grp = _setup(engine, G, t_out, dt, tau)
    wer = np.zeros((G, len(t_out)))
    wsum, occ = [], []
    switched_w = np.zeros(G)          # weight of discontinued (counted switched) walkers
    steps = 0
    j = 0
    for k in range(1, k_out[-1] + 1):
        nact = int(np.sum(engine.get_active()))
        occ.append(nact / R)
        engine.run(n_tau)
        steps += nact * n_tau
        rec, mz, w, act = _record(engine, grp, G, x_thr)
        if k == k_out[j]:
            wer[:, j] = rec
            j += 1
            if j == len(k_out):
                break
        # --- branching decision (present state only) ---
        kill = act & (mz <= mz_kill)
        switched_w += np.bincount(grp[kill], weights=w[kill], minlength=G)
        alive = act & ~kill
        src = np.where(alive, np.arange(R), -1)
        neww = np.where(alive, w, 0.0)
        cand = alive & (mz > mz_split)
        for g in range(G):
            sl = slice(g * Rg, (g + 1) * Rg)
            free = np.flatnonzero(~alive[sl]) + g * Rg
            c = np.flatnonzero(cand[sl]) + g * Rg
            if len(free) == 0 or len(c) == 0:
                continue
            if len(c) > len(free):
                c = np.sort(rng.choice(c, size=len(free), replace=False))
            half = w[c] / 2.0
            neww[c] = half
            src[free[:len(c)]] = c
            neww[free[:len(c)]] = half
        engine.resample(list(map(int, src)), list(map(float, neww)))
        wsum.append(np.bincount(grp, weights=np.asarray(engine.get_weights()), minlength=G)
                    + switched_w)
    return WERResult(t_out, wer, "roy_splitting", np.array(wsum), np.array(occ), int(steps),
                     Rg, dict(x_thr=x_thr, dt=dt, tau=tau, mz_split=mz_split, mz_kill=mz_kill,
                              switched_weight=switched_w))


# --------------------------------------------------------------------------
def _check(ok, msg):
    """Invariant check that stays active under python -O (unlike assert)."""
    if not ok:
        raise RuntimeError(msg)


def _segmented_cumsum(x, seg):
    """Inclusive prefix sum of x restarted at every change of the sorted label seg.

    Hillis-Steele doubling scan: log2(max segment length) vectorised passes;
    every partial sum only adds values of its own segment, so no cross-segment
    subtraction (and no cancellation) is involved.
    """
    s = np.array(x, dtype=float, copy=True)
    n = len(s)
    d = 1
    while d < n:
        same = seg[d:] == seg[:-d]
        add = np.where(same, s[:-d], 0.0)
        s[d:] = s[d:] + add
        d *= 2
    return s


def _we_resample(mz, w, grp, G, Rg, edges, rng):
    """Vectorised WE split/merge. Returns (src, new_w) over all R slots."""
    R = len(mz)
    nb = len(edges) - 1
    s = np.clip(1.0 - mz, 0.0, 2.0)
    b = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, nb - 1)
    key = grp * nb + b
    order = np.lexsort((np.arange(R), key))
    ks, ws, idx = key[order], w[order], np.arange(R)[order]
    uk, start, cnt = np.unique(ks, return_index=True, return_counts=True)
    Wk = np.add.reduceat(ws, start)
    # allocation: equal share of the group's Rg slots per occupied bin, the
    # remainder to randomly chosen bins of the group
    kg = uk // nb
    nocc = np.bincount(kg, minlength=G)
    base = Rg // nocc[kg]
    rem = Rg - base * nocc[kg]
    pri = rng.random(len(uk))
    o2 = np.lexsort((pri, kg))                    # random order within group
    rank = np.empty(len(uk), int)
    gstart = np.concatenate([[0], np.cumsum(nocc)[:-1]])
    rank[o2] = np.arange(len(uk)) - gstart[kg[o2]]
    nk = base + (rank < rem)
    # systematic resampling inside every key. The within-bin cumulative weight
    # is a segmented prefix sum (no global cumsum, hence no cancellation when
    # a light bin follows heavy ones), and the parent search is an exact
    # lexicographic (bin, value) merge, so a child can never pick a parent
    # from another bin.
    seg = np.repeat(np.arange(len(uk)), cnt)
    crel = _segmented_cumsum(ws, seg) / np.repeat(Wk, cnt)
    np.minimum(crel, 1.0, out=crel)
    last = start + cnt - 1
    crel[last] = 1.0
    ck = np.repeat(np.arange(len(uk)), nk)
    jj = np.arange(nk.sum()) - np.repeat(np.cumsum(nk) - nk, nk)
    U = rng.random(len(uk))
    u = (np.repeat(U, nk) + jj) / np.repeat(nk, nk)
    np.minimum(u, np.nextafter(1.0, 0.0), out=u)    # u < 1 = crel[last]
    # first parent of the same bin with crel > u (side="right")
    Np, Nc = len(ws), len(u)
    allseg = np.concatenate([seg, ck])
    allval = np.concatenate([crel, u])
    typ = np.concatenate([np.zeros(Np, np.int8), np.ones(Nc, np.int8)])
    o = np.lexsort((typ, allval, allseg))           # parents before equal-valued children
    isp = typ[o] == 0
    nbefore = np.cumsum(isp) - isp
    pos = np.empty(Nc, np.int64)
    pos[o[~isp] - Np] = nbefore[~isp]
    _check(np.all(seg[pos] == ck), "WE parent selected outside its bin")
    parent = idx[pos]
    _check(np.all(key[parent] == uk[ck]), "WE parent key mismatch")
    cw = np.repeat(Wk / nk, nk)
    # children -> slots: first child of a parent stays in the parent's slot
    cs = np.argsort(parent, kind="stable")
    ps, wsc = parent[cs], cw[cs]
    first = np.r_[True, ps[1:] != ps[:-1]]
    src = np.full(R, -1, dtype=np.int64)
    neww = np.zeros(R)
    src[ps[first]] = ps[first]
    neww[ps[first]] = wsc[first]
    ex_p, ex_w = ps[~first], wsc[~first]
    free = np.flatnonzero(src < 0)                  # ascending slot = grouped by group
    og = np.argsort(grp[ex_p], kind="stable")
    ex_p, ex_w = ex_p[og], ex_w[og]
    _check(len(free) == len(ex_p), "WE allocation mismatch")
    _check(np.all(grp[free] == grp[ex_p]), "WE child crossed a group")
    src[free] = ex_p
    neww[free] = ex_w
    return src, neww, len(uk) / G


def weighted_ensemble(engine, G, t_out, dt, tau, edges=None, x_thr=-0.5, seed=0):
    """Weighted-ensemble WER(t) with fixed slot count (all slots always active)."""
    rng = np.random.default_rng(seed)
    edges = default_edges() if edges is None else np.asarray(edges, float)
    R, Rg, n_tau, t_out, k_out, grp = _setup(engine, G, t_out, dt, tau)
    wer = np.zeros((G, len(t_out)))
    wsum, occ, nbins = [], [], []
    steps = 0
    j = 0
    for k in range(1, k_out[-1] + 1):
        nact = int(np.sum(engine.get_active()))
        occ.append(nact / R)
        engine.run(n_tau)
        steps += nact * n_tau
        rec, mz, w, act = _record(engine, grp, G, x_thr)
        if k == k_out[j]:
            wer[:, j] = rec
            j += 1
            if j == len(k_out):
                break
        src, neww, nb_occ = _we_resample(mz, w, grp, G, Rg, edges, rng)
        engine.resample(list(map(int, src)), list(map(float, neww)))
        wsum.append(np.bincount(grp, weights=np.asarray(engine.get_weights()), minlength=G))
        nbins.append(nb_occ)
    return WERResult(t_out, wer, "weighted_ensemble", np.array(wsum), np.array(occ),
                     int(steps), Rg, dict(x_thr=x_thr, dt=dt, tau=tau, edges=edges,
                                          mean_occupied_bins=np.array(nbins)))
