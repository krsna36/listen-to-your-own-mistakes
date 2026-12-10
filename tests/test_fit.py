"""Unit tests of the persistence fit on synthetic errors with a known persistence structure."""
import numpy as np
import pytest

from bpwa import fit as F
from bpwa import signals as S


def _episodes(n_ep=60, n=12, rho_dirs=3, seed=0, T=500):
    """Errors that persist along `rho_dirs` coordinates (e_{t+1} = 0.9 e_t) and are fresh noise elsewhere."""
    rng = np.random.default_rng(seed)
    E_all, plans = [], []
    for _ in range(n_ep):
        plan_t = list(range(0, T, 3))
        E = np.full((T, n), np.nan)
        for tau in plan_t:
            e = rng.normal(size=n)
            for j in (1, 2, 3):
                t = tau + j
                if t < T:
                    keep = np.zeros(n); keep[:rho_dirs] = 0.9
                    e = np.where(keep > 0, 0.9 * e, rng.normal(size=n))
                    if j == 1:
                        e = rng.normal(size=n) * np.where(keep > 0, 3.0, 1.0)
                    E[t] = e
        E_all.append(E); plans.append(plan_t)
    return E_all, plans


def test_pairs_use_ages_one_and_two_only_and_consecutive_ticks():
    E_all, plans = _episodes(n_ep=2)
    X, Y = F.persistence_pairs(E_all, plans)
    # per plan: pairs (age1 -> age2) and (age2 -> age3) = 2 pairs, 166 full plans per episode
    assert X.shape == Y.shape and X.shape[0] == 2 * 2 * 166
    assert X.shape[1] == 12


def test_ridge_map_recovers_the_persistence_and_V_spans_the_persistent_coordinates():
    E_all, plans = _episodes()
    out = F.fit_persistence(E_all, plans, m=3)
    M, V = out["M"], out["V"]
    assert V.shape == (12, 3)
    assert np.allclose(V.T @ V, np.eye(3), atol=1e-10)
    # the top-3 right singular vectors should concentrate on coordinates 0-2 (the persistent ones)
    mass = (V[:3] ** 2).sum()
    assert mass > 0.9 * 3
    # MW reads a persistent perturbation much more than a transient one of the same norm
    e_p, e_t = np.zeros(12), np.zeros(12)
    e_p[0], e_t[8] = 1.0, 1.0
    assert S.mw(e_p, M) > 3 * S.mw(e_t, M)
    assert out["route"] in ("torch", "numpy", "numpy-fallback")


def test_ridge_is_the_closed_form_and_float64():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 5)); B = rng.normal(size=(5, 5)); Y = X @ B.T
    M = F.ridge_map(X, Y, rel=1e-12)
    assert M.dtype == np.float64 and np.allclose(M, B, atol=1e-6)


def test_min_principal_cos_and_column_match_are_sign_invariant():
    rng = np.random.default_rng(2)
    Q, _ = np.linalg.qr(rng.normal(size=(9, 4)))
    flipped = Q * np.array([1, -1, 1, -1])
    assert F.min_principal_cos(Q, flipped) == pytest.approx(1.0)
    cs, dmax = F.column_match(Q, flipped)
    assert cs == pytest.approx(1.0) and dmax < 1e-12
    with pytest.raises(ValueError):
        F.min_principal_cos(Q, Q[:, :3])


def test_top_right_singular_with_repeated_zero_singular_values_has_the_right_subspace():
    """The case that broke torch's SVD on one checkpoint: many repeated exactly-zero singular values.  The top-m subspace must still be eigh(M^T M)'s."""
    rng = np.random.default_rng(3)
    A = rng.normal(size=(20, 4)); B = rng.normal(size=(4, 20))
    M = A @ B                                         # rank 4: 16 exactly-zero singular values
    V, S_, route = F.top_right_singular(M, m=4)
    W = np.linalg.eigh(M.T @ M)[1][:, ::-1][:, :4]
    assert F.min_principal_cos(V, W) > 1 - 1e-10
    assert S_[3] > 1e-8 and S_[4] < 1e-8
