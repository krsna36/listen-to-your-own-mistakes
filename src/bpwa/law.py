"""The staleness-forecast law (SF): a signal-free statistic that predicts which alarm will be better, before any closed-loop test.

On a log of the planner running with NO alarm (signal-free), at every tick t at plan age a in {1, 2} whose next tick is on the same
plan, record
        s_X(t)  the alarm X's signal squared at t,
        v(t)    the planner's own squared error at t + 1, ||e_own(t+1)||^2   (the "staleness" it is going to have next tick).
An alarm firing on the top fraction q = 0.34 of its own signal (per age, strict >, numpy linear percentile) captures
        G(X) = (sum of v over the ticks X fires on) / (sum of v over all ticks),   ages pooled.
The law's statistic is  D = G(own) - G(X)  (positive: own forecasts next-tick staleness better than X; the law calls own the better alarm).
It is "frozen before each test": D and its interval are computed on stored signal-free logs, written down, and only then is the
closed-loop experiment run.  Its assumption (stated in the paper, NOT proved here) is that next-tick error is a proxy for the value of replanning.

All of the below is extracted from experiments/tdmpc2/e130_prefreeze.py (sf_episodes, sf_signal, sf_prep, sf_G) and
analysis/e139_review_work/p8_pf_freeze.py (boot, the held-out D with a std-lib bootstrap).
"""
from __future__ import annotations

import random
from typing import Dict, List, Sequence

import numpy as np

SF_AGES = (1, 2)
SF_Q = 0.34


def sf_arrays(E_own: np.ndarray, E_x: np.ndarray, plan_ages: Sequence) -> Dict[int, np.ndarray]:
    """Per age a in {1, 2}: an array of rows (dot_own(t), <e_own, e_x>(t), ||e_x||(t), v = dot_own(t + 1)) over the eligible ticks of ONE episode.

    E_own, E_x : (T, n) open-loop error vectors of own and of the alarm's predictor (NaN where undefined)
    plan_ages  : age_t per tick (None before the first plan)
    Provenance: experiments/tdmpc2/e130_prefreeze.py::sf_episodes (the joint-log fields dot_own, dot_ft_sel, sig_ft_sel).
    """
    T = len(E_own)
    do = np.where(np.isnan(E_own[:, 0]), np.nan, (E_own * E_own).sum(1))
    dx = np.where(np.isnan(E_own[:, 0]), np.nan, (E_own * E_x).sum(1))
    sx = np.where(np.isnan(E_x[:, 0]), np.nan, np.linalg.norm(E_x, axis=1))
    out = {a: [] for a in SF_AGES}
    for t in range(1, T - 1):
        a = plan_ages[t]
        if a in SF_AGES and plan_ages[t + 1] == a + 1 and not np.isnan(do[t]) and not np.isnan(do[t + 1]):
            out[a].append((do[t], dx[t], sx[t], do[t + 1]))
    return {a: np.array(v, float).reshape(-1, 4) for a, v in out.items()}


def sf_signal(X: np.ndarray, k) -> np.ndarray:
    """|e_own - k d|^2 per tick, d = e_own - e_x:  (1-k)^2 dot_own + 2k(1-k) <e_own, e_x> + k^2 ||e_x||^2;  k = 'd': the pure difference |d|^2.

    Provenance: experiments/tdmpc2/e130_prefreeze.py::sf_signal.
    """
    do, dh, sh = X[:, 0], X[:, 1], X[:, 2]
    if k == "d":
        return do - 2.0 * dh + sh * sh
    k = float(k)
    return (1.0 - k) ** 2 * do + 2.0 * k * (1.0 - k) * dh + k * k * sh * sh


def sf_prep(episodes: List[Dict[int, np.ndarray]], ks: Sequence) -> Dict[int, List[np.ndarray]]:
    """Per age, per episode: the stacked signals for every k in ks (columns) and v (the last column).  Provenance: e130_prefreeze.py::sf_prep."""
    return {a: [np.column_stack([sf_signal(e[a], k) for k in ks] + [e[a][:, 3]]) for e in episodes] for a in SF_AGES}


def sf_G(pre: Dict[int, List[np.ndarray]], idx: Sequence[int], nk: int, q: float = SF_Q) -> np.ndarray:
    """G for every k (column) on the episodes idx (repeats allowed): per age fire on s > the (1 - q) percentile (strict >), G = fired v / all v, ages pooled.

    Provenance: experiments/tdmpc2/e130_prefreeze.py::sf_G.
    """
    num = np.zeros(nk)
    den = 0.0
    for a in SF_AGES:
        X = np.concatenate([pre[a][i] for i in idx])
        v = X[:, -1]
        th = np.percentile(X[:, :-1], 100.0 * (1.0 - q), axis=0)
        num += np.array([v[X[:, j] > th[j]].sum() for j in range(nk)])
        den += v.sum()
    return num / den


def sf_D(episodes: List[Dict[int, np.ndarray]], B: int = 10000, seed: int = 139100) -> dict:
    """D = G(own) - G(X) with a 95% percentile episode-bootstrap interval, in the std-lib form used for held-out splits.

    The alarm X is the second signal: k = 1 on sf_arrays built with E_x = X's error vector (own is k = 0 of the same arrays).
    Provenance: analysis/e139_review_work/p8_pf_freeze.py::boot (random.Random(seed), [rng.randrange(n) for _ in range(n)], np.percentile 2.5 / 97.5).
    """
    pre = sf_prep(episodes, [0.0, 1.0])
    n = len(episodes)
    g = sf_G(pre, range(n), 2)
    rng = random.Random(seed)
    D = np.empty(B)
    for b in range(B):
        gb = sf_G(pre, [rng.randrange(n) for _ in range(n)], 2)
        D[b] = gb[0] - gb[1]
    return dict(G_own=float(g[0]), G_x=float(g[1]), D=float(g[0] - g[1]), lo=float(np.percentile(D, 2.5)), hi=float(np.percentile(D, 97.5)), share_nonneg=float((D >= 0).mean()))
