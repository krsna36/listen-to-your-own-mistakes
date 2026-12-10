"""The clean signals against STORED records.

The fixture is the first three episodes of the E145 Stage-0 log (hopper-hop, TD-MPC2 5M checkpoint 2, K3 clock, push-free; 500 ticks each):
the observations and executed actions that were fed to the planner, and the signals the experiment code LOGGED at each tick (own's surprise
sig_dev, PF-32 sig_pf, ||M e|| sig_mw, CUSUM sig_cusum).  The tests encode the observations with the released checkpoint, recompute the
signals with bpwa's clean implementation and compare with the logged values under the registered PLUMB rule: p99 |difference| < 1e-4
and max |difference| < 1e-3 (experiments/tdmpc2/e145_plumb.py).

Tests marked requires_checkpoint need BPWA_TDMPC2_CKPT (the released hopper-hop-2.pt) and are skipped otherwise.
"""
import hashlib

import numpy as np
import pytest

from bpwa import signals as S


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_fitted_matrices_have_the_registered_sha256(data_dir):
    want = dict(l.split()[::-1] for l in open(data_dir / "matrices" / "SHA256SUMS"))
    assert want["pf32_V.npy"] == "d2a89fb90a86cf6f1f74b8d55bc128acedcd9cad48cd42d34d146a6fccd037da"      # e139_select.V_SHA256 (E139-R)
    assert want["pf_M.npy"] == "0a40b1f66125466fc44e831f30ea48535a194aedbc6dab1e7089dded03057b39"        # e145_select.M_SHA256
    assert want["pf32_V_c1.npy"] == "b2aeb8533744e95709affadabfb5c2363856a7ebcaf3512bcea3279289691b99"   # e145_select.V_C_SHA256
    for name, h in want.items():
        assert _sha(data_dir / "matrices" / name) == h


def test_V_is_orthonormal_float64_and_M_is_the_registered_shape(data_dir):
    V = np.load(data_dir / "matrices" / "pf32_V.npy")
    M = np.load(data_dir / "matrices" / "pf_M.npy")
    assert V.shape == (512, 32) and V.dtype == np.float64 and M.shape == (512, 512) and M.dtype == np.float64
    assert np.allclose(V.T @ V, np.eye(32), atol=1e-10)
    # V is the top-32 right-singular subspace of M (E145 'M-LINK': Vh[:32].T of the loaded M equals pf32_V.npy)
    from bpwa.fit import min_principal_cos, top_right_singular
    V2, S_, _ = top_right_singular(M, 32)
    assert min_principal_cos(V, V2) > 1 - 1e-9
    assert S_[31] > S_[32]                           # the registered gap at m = 32 (1.7155 > 1.6552)
    assert S_[0] == pytest.approx(13.017588, abs=1e-5) and S_[31] == pytest.approx(1.7155, abs=1e-4)


def test_cusum_recomputed_from_the_logged_own_surprise_equals_the_logged_cusum(log0_episodes):
    """CUSUM-PLUMB: g from the logged sig_dev and plan ticks (KAPPA = 0.37665) equals the logged sig_cusum within k x 5e-6 + 5e-7 (rounding of the log)."""
    for r in log0_episodes:
        g = S.cusum_from_log(r["sig_dev"], r["plan_t"], 0.37665)
        for t, (a, b) in enumerate(zip(g, r["sig_cusum"])):
            assert (a is None) == (b is None), t
            if a is not None:
                assert abs(a - b) <= 6 * 5e-6 + 5e-7 + 1e-9, (t, a, b)


def _signals_from_log(r, lat, V, M):
    obs = np.array(r["obs"], np.float32)
    act = np.array(r["act"], np.float32)
    Z = np.stack([lat.encode(o) for o in obs])
    E = S.rollout_errors(lambda z, a: lat.next(z, a), Z, act, r["plan_t"], max_age=6)
    out = dict(dev=[], pf=[], mw=[])
    for t in range(500):
        if np.isnan(E[t, 0]):
            for k in out:
                out[k].append(None)
        else:
            out["dev"].append(S.own(E[t])); out["pf"].append(S.pf(E[t], V)); out["mw"].append(S.mw(E[t], M))
    return out


@pytest.mark.requires_checkpoint
def test_clean_own_pf_and_mw_reproduce_the_logged_signals(log0_episodes, latent_model, data_dir):
    V = np.load(data_dir / "matrices" / "pf32_V.npy")
    M = np.load(data_dir / "matrices" / "pf_M.npy")
    diffs = {"dev": [], "pf": [], "mw": []}
    for r in log0_episodes:
        mine = _signals_from_log(r, latent_model, V, M)
        logged = dict(dev=r["sig_dev"], pf=r["sig_pf"], mw=r["sig_mw"])
        for k in diffs:
            assert [x is None for x in mine[k]] == [x is None for x in logged[k]], "the logged and the reconstructed tick sets must be the same (%s)" % k
            diffs[k] += [abs(a - b) for a, b in zip(mine[k], logged[k]) if a is not None]
    for k, d in diffs.items():
        d = np.array(d)
        assert len(d) > 1000
        assert np.percentile(d, 99) < 1e-4, (k, np.percentile(d, 99))
        assert d.max() < 1e-3, (k, d.max())


@pytest.mark.requires_checkpoint
def test_pf_is_never_above_own_and_mw_differs_from_pf(log0_episodes, latent_model, data_dir):
    V = np.load(data_dir / "matrices" / "pf32_V.npy")
    M = np.load(data_dir / "matrices" / "pf_M.npy")
    r = log0_episodes[0]
    mine = _signals_from_log(r, latent_model, V, M)
    for d, p in zip(mine["dev"], mine["pf"]):
        if d is not None:
            assert p <= d + 1e-9
    assert any(abs(a - b) > 1e-3 for a, b in zip(mine["pf"], mine["mw"]) if a is not None)


@pytest.mark.requires_checkpoint
def test_refit_on_the_fixture_runs_end_to_end(log0_episodes, latent_model):
    """A smoke test of the whole fit (encode -> open-loop errors -> pairs -> ridge -> SVD) on the 3 stored episodes (996 pairs; not the registered matrix)."""
    from bpwa import fit as F
    E_all, plans = [], []
    for r in log0_episodes:
        Z = latent_model.encode(np.array(r["obs"], np.float32))
        E_all.append(S.rollout_errors(latent_model.next, Z, np.array(r["act"], np.float32), r["plan_t"], max_age=3, batched=True))
        plans.append(r["plan_t"])
    out = F.fit_persistence(E_all, plans, m=32)
    assert out["n_pairs"] == 996 and out["V"].shape == (512, 32) and out["M"].shape == (512, 512)
    assert np.allclose(out["V"].T @ out["V"], np.eye(32), atol=1e-10)
    assert out["S"][31] >= out["S"][32]


@pytest.mark.requires_checkpoint
def test_batched_and_per_plan_rollouts_agree(log0_episodes, latent_model):
    r = log0_episodes[0]
    Z = latent_model.encode(np.array(r["obs"], np.float32))
    A = np.array(r["act"], np.float32)
    a = S.rollout_errors(latent_model.next, Z, A, r["plan_t"], max_age=3, batched=True)
    b = S.rollout_errors(latent_model.next, Z, A, r["plan_t"], max_age=3, batched=False)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.nanmax(np.abs(a - b)) < 1e-5
