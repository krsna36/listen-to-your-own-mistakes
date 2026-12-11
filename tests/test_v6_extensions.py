"""Unit tests for v6 extensions: lag-0 PCA covariance control, Frobenius orthogonality,
zero-fit lag-1 EMA alarm, and System-1 (between_policy) + System-2 arbitration."""
import numpy as np
import pytest

from bpwa import (
    EMALag1Alarm,
    OwnAlarm,
    PNSEAlarm,
    QuadraticAlarm,
    fit_lag0_covariance,
    fit_pnse,
    frobenius_cosine_persistence_pca,
    run_episode,
)


def test_fit_lag0_covariance_and_frobenius_cosine():
    rng = np.random.default_rng(7)
    # Construct residuals with drift along axis 0 and high-variance white jitter along axis 1
    d = 6
    E_list, pt_list = [], []
    for _ in range(10):
        T = 40
        E = np.full((T, d), np.nan)
        pt = list(range(0, T, 5))
        for tau in pt:
            drift = rng.normal(0.0, 0.5)
            for age in range(1, 5):
                t = tau + age
                if t >= T:
                    break
                v = np.zeros(d)
                v[0] = drift * age
                v[1] = rng.normal(0.0, 4.0)
                v[2:] = rng.normal(0.0, 0.1, size=d - 2)
                E[t] = v
        E_list.append(E)
        pt_list.append(pt)

    cov = fit_lag0_covariance(E_list)
    S, S_half = cov["Sigma"], cov["Sigma_sqrt"]
    assert S.shape == (d, d)
    assert np.allclose(S, S.T, atol=1e-12)
    assert np.allclose(S_half @ S_half, S, atol=1e-10)

    M = fit_pnse(E_list, pt_list)["M"]
    cos_f = frobenius_cosine_persistence_pca(M, S)
    assert 0.0 <= cos_f <= 1.0
    # Persistent axis 0 is nearly orthogonal to high-variance white-jitter axis 1
    assert cos_f < 0.25

    # Exact edge cases: identical PSD matrices -> 1.0; orthogonal projectors -> 0.0
    P0 = np.diag([1.0, 0.0, 0.0])
    P1 = np.diag([0.0, 1.0, 0.0])
    assert np.isclose(frobenius_cosine_persistence_pca(P0, P0), 1.0)
    assert np.isclose(frobenius_cosine_persistence_pca(P0, P1), 0.0)


def test_ema_lag1_alarm_reset_and_averaging():
    alarm = EMALag1Alarm()
    preds = np.zeros((4, 3), dtype=np.float64)
    alarm.on_plan(np.zeros(3), np.zeros((4, 1)), preds)

    # age 1: reset to e_1
    e1 = np.array([3.0, 4.0, 0.0])
    assert np.isclose(alarm.read(e1, 1), 5.0)

    # age 2: 0.5 * (e_2 + e_1)
    e2 = np.array([-3.0, -4.0, 0.0])
    assert np.isclose(alarm.read(e2, 2), 0.0)

    # age 3: 0.5 * (e_3 + e_2)
    e3 = np.array([3.0, 4.0, 2.0])
    expected = np.linalg.norm(0.5 * (e3 + e2))
    assert np.isclose(alarm.read(e3, 3), expected)

    # on_plan clears _e_prev
    alarm.on_plan(np.zeros(3), np.zeros((4, 1)), preds)
    assert alarm._e_prev is None


class _ToyEnv:
    def __init__(self):
        self.actions = []
        self.x = np.zeros(2, dtype=np.float64)

    def reset(self, ep: int):
        self.actions = []
        self.x = np.zeros(2, dtype=np.float64)
        return self.x.copy()

    def step(self, act, t: int):
        a = np.asarray(act, dtype=np.float64).reshape(-1)
        self.actions.append(a.copy())
        self.x = self.x + a
        return self.x.copy(), float(a[0])


class _ToyPlanner:
    def encode(self, obs):
        return np.asarray(obs, dtype=np.float64)

    def plan(self, obs, t0, prev, k):
        # Cached open-loop actions are +1.0; nominal predictions stay at obs
        cache = np.ones((6, 2), dtype=np.float64)
        preds = np.repeat(np.asarray(obs, dtype=np.float64)[None, :], 6, axis=0)
        return cache, None, preds


def test_run_episode_between_policy_arbitration():
    env = _ToyEnv()
    planner = _ToyPlanner()
    pi0_calls = []

    def pi0(obs, z):
        pi0_calls.append(z.copy())
        return np.array([0.2, 0.0], dtype=np.float64)

    # Threshold 1.1: replan at t=0 (act=[1,1], x=[1,1], e_1=0? no preds[0]=0 -> e_1=[1,1] norm=1.414 > 1.1 -> replan!)
    # Use threshold 1.5 so age 1 uses pi0 ([0.2, 0]), then age 2 has e=[1.2, 1.0] norm=1.562 > 1.5 -> replans!
    ep = run_episode(
        env, planner, ep=0, alarm=OwnAlarm(), theta=1.5, T=8, hc=6, between_policy=pi0
    )
    assert ep.plan_t[0] == 0
    assert len(pi0_calls) > 0
    # At every replan tick, cached action [1, 1] was executed; at non-replan ticks, pi0 [0.2, 0.0] was executed.
    plan_set = set(ep.plan_t)
    for t, act in enumerate(env.actions):
        if t in plan_set:
            assert np.allclose(act, [1.0, 1.0])
        else:
            assert np.allclose(act, [0.2, 0.0])
    # And QuadraticAlarm with Q_half=Sigma_sqrt works seamlessly with between_policy
    ep_q = run_episode(
        env, planner, ep=0, alarm=QuadraticAlarm(Q_half=np.eye(2)), theta=1.5, T=8, hc=6, between_policy=pi0
    )
    assert ep_q.plan_t == ep.plan_t
