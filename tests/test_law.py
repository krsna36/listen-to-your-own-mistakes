"""The staleness-forecast law on synthetic logs and its hand-checkable pieces."""
import numpy as np
import pytest

from bpwa import law as L
from bpwa import signals as S


def test_sf_G_hand_case():
    # one episode, age 1 only: signals (squared) and v; fire on the top 34% by strict >
    X = np.array([[1.0, 0, 0, 10.0], [2.0, 0, 0, 20.0], [3.0, 0, 0, 30.0], [4.0, 0, 0, 40.0], [5.0, 0, 0, 50.0], [6.0, 0, 0, 60.0]])
    col = np.column_stack([L.sf_signal(X, 0.0), X[:, 3]])
    pre = {1: [col], 2: [col]}                                # the same rows at both ages: G pools the ages
    g = L.sf_G(pre, [0], 1, q=0.34)
    th = np.percentile(X[:, 0], 66.0)
    want = X[X[:, 0] > th][:, 3].sum() / X[:, 3].sum()
    assert g[0] == pytest.approx(want)


def test_sf_signal_k0_is_own_and_k1_is_the_rival():
    X = np.array([[4.0, 1.0, 3.0, 0.0]])        # |e_own|^2 = 4, <e_own, e_x> = 1, |e_x| = 3
    assert L.sf_signal(X, 0.0)[0] == pytest.approx(4.0)
    assert L.sf_signal(X, 1.0)[0] == pytest.approx(9.0)
    assert L.sf_signal(X, "d")[0] == pytest.approx(4.0 - 2.0 + 9.0)


def _synthetic(n_ep, own_informative, seed=0, T=500):
    """Errors whose next-tick size is predicted by own's size (own_informative) or by nothing (the rival reads noise)."""
    rng = np.random.default_rng(seed)
    eps = []
    plan_t = list(range(0, T, 3))
    ages = S.plan_ages(plan_t, T)
    for _ in range(n_ep):
        Eo = np.full((T, 4), np.nan); Ex = np.full((T, 4), np.nan)
        scale = 1.0
        for t in range(1, T):
            if ages[t] is None:
                continue
            if ages[t] == 1:
                scale = np.exp(rng.normal())
            Eo[t] = rng.normal(size=4) * (scale if own_informative else 1.0)
            Ex[t] = rng.normal(size=4)            # the accurate rival's error: white, unrelated to the staleness
        eps.append(L.sf_arrays(Eo, Ex, ages))
    return eps


def test_D_is_positive_when_own_carries_the_staleness_and_zero_otherwise():
    eps = _synthetic(40, True, seed=1)
    r = L.sf_D(eps, B=300, seed=3)
    assert r["D"] > 0.02 and r["lo"] > 0 and r["G_own"] > r["G_x"]
    eps0 = _synthetic(40, False, seed=2)
    r0 = L.sf_D(eps0, B=300, seed=3)
    assert abs(r0["D"]) < 0.06 and r0["lo"] < 0 < r0["hi"]


def test_sf_D_is_deterministic_for_a_seed():
    eps = _synthetic(10, True, seed=4)
    assert L.sf_D(eps, B=50, seed=9) == L.sf_D(eps, B=50, seed=9)
