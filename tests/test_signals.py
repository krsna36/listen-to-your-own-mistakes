"""Pure unit tests of the alarm signals (no model, no data)."""
import math

import numpy as np
import pytest

from bpwa import signals as S


def test_own_is_the_euclidean_norm():
    assert S.own(np.array([3.0, 4.0])) == 5.0


def test_blend_k0_is_own_k1_is_rival_and_squared_form_matches_sf_signal():
    rng = np.random.default_rng(0)
    eo, ex = rng.normal(size=8), rng.normal(size=8)
    assert S.blend(eo, ex, 0.0) == pytest.approx(S.own(eo))
    assert S.blend(eo, ex, 1.0) == pytest.approx(S.own(ex))
    from bpwa.law import sf_signal
    row = np.array([[eo @ eo, eo @ ex, np.linalg.norm(ex), 0.0]])
    for k in (-2.0, -1.0, -0.5, 0.5, 2.0, 3.0):
        assert S.blend(eo, ex, k) ** 2 == pytest.approx(sf_signal(row, k)[0])
    assert S.mirror(eo, ex) == pytest.approx(S.blend(eo, ex, -1.0))


def test_blend_predictions_matches_the_error_form():
    rng = np.random.default_rng(1)
    z, ho, hr = rng.normal(size=5), rng.normal(size=5), rng.normal(size=5)
    for k in (-1.0, 0.0, 0.7, 2.0):
        e_blend = z - S.blend_predictions(ho, hr, k)
        assert np.linalg.norm(e_blend) == pytest.approx(S.blend(z - ho, z - hr, k))


def test_pf_with_orthonormal_columns_never_exceeds_own_and_equals_it_on_the_subspace():
    rng = np.random.default_rng(2)
    Q, _ = np.linalg.qr(rng.normal(size=(10, 3)))
    e = Q @ rng.normal(size=3)
    assert S.pf(e, Q) == pytest.approx(S.own(e))
    f = rng.normal(size=10)
    assert S.pf(f, Q) <= S.own(f) + 1e-12


def test_mw_with_identity_is_own():
    e = np.arange(1.0, 6.0)
    assert S.mw(e, np.eye(5)) == pytest.approx(S.own(e))


def test_cusum_step_and_series_reset_after_the_signal_is_read():
    assert S.cusum_step(0.0, 0.1, 0.3) == 0.0
    assert S.cusum_step(0.5, 0.4, 0.3) == pytest.approx(0.6)
    d = [None, 0.5, 0.5, 0.5, None, 0.5]          # ticks 1-3 on plan 0, plan at tick 4, tick 5 on the new plan
    rep = [True, False, False, False, True, False]
    g = S.cusum_series(d, rep, kappa=0.2)
    assert g[0] is None and g[4] is None
    assert g[1:4] == pytest.approx([0.3, 0.6, 0.9])
    assert g[5] == pytest.approx(0.3)             # g restarted from 0 at the replan


def test_error_vector_ages():
    ref = np.array([[1.0, 0.0], [2.0, 0.0]])
    assert S.error_vector(np.array([1.5, 1.0]), ref, 0) is None
    assert S.error_vector(np.array([1.5, 1.0]), ref, 3) is None
    assert S.error_vector(np.array([1.5, 1.0]), ref, 2).tolist() == [-0.5, 1.0]


def test_rollout_open_loop_and_rollout_errors_agree_on_a_linear_model():
    A = np.array([[0.9, 0.1], [0.0, 0.8]])
    nxt = lambda z, a: A @ z + a
    z0 = np.array([1.0, -1.0])
    acts = np.array([[0.1, 0.0], [0.0, 0.1], [0.2, 0.2]])
    zh = S.rollout_open_loop(nxt, z0, acts)
    assert zh.shape == (3, 2) and np.allclose(zh[0], A @ z0 + acts[0])
    # a "world" equal to the model plus a constant drift: the error at age j is j * drift (to first order for this linear map)
    Z = [z0]
    for a in acts:
        Z.append(nxt(Z[-1], a) + 0.05)
    Z = np.stack(Z)
    E = S.rollout_errors(nxt, Z, acts, plan_t=[0], max_age=3)
    assert np.isnan(E[0]).all()                    # age 0 is undefined
    assert np.allclose(E[1], 0.05)
    assert np.isfinite(E[1:3]).all()


def test_plan_ages():
    ag = S.plan_ages([0, 3], T=8)
    assert ag == [None, 1, 2, 3, 1, 2, 3, 4]
