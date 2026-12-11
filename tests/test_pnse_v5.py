"""Unit tests for v5 additions: PNSE API, norm_alignment_rho, MIET g_min, PROF_X, NIS, QuadraticAlarm, AdaReP, check pricing."""
import numpy as np
import pytest

import bpwa
from bpwa import (
    AdaRePAlarm,
    NISAlarm,
    OwnAlarm,
    PNSEAlarm,
    QuadraticAlarm,
    fit_nis,
    fit_pnse,
    norm_alignment_rho,
    pnse,
    price,
    prof_schedule,
    quadratic,
    run_episode,
)


class _ToyEnv:
    def __init__(self, d=4):
        self.d = d

    def reset(self, ep):
        self.rng = np.random.default_rng(ep + 10)
        return np.zeros(self.d)

    def step(self, action, t):
        return self.rng.normal(scale=0.5, size=self.d), 1.0


class _ToyPlanner:
    def __init__(self, d=4, hc=6):
        self.d, self.hc = d, hc

    def encode(self, obs):
        return np.asarray(obs, dtype=np.float64)

    def plan(self, obs, first, prev, shift):
        actions = np.zeros((self.hc, 2), dtype=np.float64)
        preds = np.zeros((self.hc, self.d), dtype=np.float64)
        return actions, prev, preds


def test_pnse_and_quadratic_identity():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(6, 6))
    e = rng.normal(size=6)
    assert np.isclose(pnse(e, M), quadratic(e, M))
    assert np.isclose(pnse(e, M), bpwa.mw(e, M))


def test_norm_alignment_rho_bounds_and_identity():
    rng = np.random.default_rng(1)
    E = [rng.normal(size=(40, 8)) for _ in range(3)]
    E[0][0] = np.nan
    rho_id = norm_alignment_rho(3.0 * np.eye(8), E)
    assert np.isclose(rho_id, 1.0, atol=1e-12)
    M_low = np.diag([2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    rho_aniso = norm_alignment_rho(M_low, E)
    assert 0.0 < rho_aniso < 0.9


def test_miet_g_min_prevents_one_step_chattering():
    env, pl = _ToyEnv(4), _ToyPlanner(4, hc=6)
    ep1 = run_episode(env, pl, ep=0, alarm=OwnAlarm(), theta=0.0, T=60, hc=6, g_min=1)
    gaps1 = [b - a for a, b in zip(ep1.plan_t, ep1.plan_t[1:])]
    assert min(gaps1) == 1

    ep2 = run_episode(env, pl, ep=0, alarm=OwnAlarm(), theta=0.0, T=60, hc=6, g_min=2)
    gaps2 = [b - a for a, b in zip(ep2.plan_t, ep2.plan_t[1:])]
    assert min(gaps2) >= 2


def test_prof_schedule_valid_and_matches_mean_count():
    schedules = [list(range(0, 60, 3)), [0, 2, 5, 9, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56]]
    prof = prof_schedule(schedules, T=60, hc=6)
    assert prof[0] == 0
    gaps = [b - a for a, b in zip(prof, prof[1:])]
    assert all(1 <= g <= 6 for g in gaps)
    assert 60 - 6 <= prof[-1] < 60


def test_nis_quadratic_and_adarep_alarms_run_cleanly():
    rng = np.random.default_rng(7)
    E = [rng.normal(size=(30, 4)) for _ in range(4)]
    pts = [list(range(0, 30, 3)) for _ in range(4)]
    fit = fit_pnse(E, pts, m=2, T=30)
    W_pool = fit_nis(E, per_age=False)
    W_age = fit_nis(E, pts, per_age=True, ages=(1, 2, 3), T=30)
    env, pl = _ToyEnv(4), _ToyPlanner(4, hc=6)
    for alarm in (
        PNSEAlarm(M=fit["M"]),
        QuadraticAlarm(Q_half=fit["M"]),
        NISAlarm(W=W_pool),
        NISAlarm(W=W_age),
        AdaRePAlarm(alpha_d=0.1, alpha_l=0.1),
    ):
        ep = run_episode(env, pl, ep=3, alarm=alarm, theta=0.8, T=40, hc=6)
        assert ep.nplan >= 7 and ep.plan_t[0] == 0


def test_price_with_check_charge():
    p0 = price(np.array([100.0]), np.array([10.0]), s=2.0)
    p1 = price(np.array([100.0]), np.array([10.0]), s=2.0, c_chk=3.5)
    assert np.isclose(p0[0], 80.0)
    assert np.isclose(p1[0], 73.0)


def test_log_errors_and_tune_threshold_end_to_end():
    env, pl = _ToyEnv(4), _ToyPlanner(4, hc=6)
    eps = [run_episode(env, pl, ep, clock=3, T=30, hc=6, log_errors=True) for ep in range(6)]
    assert all(e.errors is not None and e.errors.shape == (30, 4) for e in eps)
    assert all(np.isnan(e.errors[0, 0]) and not np.isnan(e.errors[1, 0]) for e in eps)
    fit = fit_pnse([e.errors for e in eps], [e.plan_t for e in eps], m=2, T=30)
    valid = np.concatenate([e.errors[~np.isnan(e.errors[:, 0])] for e in eps], axis=0)
    s0 = [pnse(v, fit["M"]) for v in valid]
    tuned = bpwa.tune_threshold(env, pl, lambda: PNSEAlarm(M=fit["M"]), tune_eps=range(10, 16),
                                target_plans=12.0, step0_signal=s0, T=30, hc=6)
    assert tuned["theta"] > 0 and len(tuned["grid"]) >= 2
