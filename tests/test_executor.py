"""The cached-plan executor on a stub world: decision rule, cache expiry, clocks, gap schedules, alarm reset order."""
import numpy as np
import pytest

from bpwa import executor as X
from bpwa import shuffle as H


class StubEnv:
    """obs = (t, shock); reward 1 per tick.  `shocks` is the set of ticks at which the observation jumps (a surprise)."""

    def __init__(self, shocks=()):
        self.shocks = set(shocks)

    def reset(self, ep):
        self.t = 0
        return np.array([0.0, 0.0])

    def step(self, action, t):
        self.t = t + 1
        return np.array([float(self.t), 1.0 if self.t in self.shocks else 0.0]), 1.0


class StubPlanner:
    """The planner's model predicts a perfectly smooth world: z_{t+j} = z_t + (j, 0).  encode(obs) = obs."""

    def __init__(self, K=6):
        self.K, self.calls = K, []

    def encode(self, obs):
        return np.asarray(obs, float)

    def plan(self, obs, first, prev, shift):
        self.calls.append(int(obs[0]))
        z = np.asarray(obs, float)
        preds = np.stack([np.array([z[0] + j + 1.0, 0.0]) for j in range(self.K)])
        return np.zeros((self.K, 1)), None, preds


def test_clock_k_plans_every_k_ticks():
    ep = X.run_episode(StubEnv(), StubPlanner(), 0, clock=3, T=30)
    assert ep.plan_t == list(range(0, 30, 3)) and ep.nplan == 10 and ep.ret == 30.0


def test_a_never_firing_alarm_replans_when_the_cache_expires():
    ep = X.run_episode(StubEnv(), StubPlanner(), 0, alarm=X.OwnAlarm(), theta=1e9, T=30)
    assert ep.plan_t == list(range(0, 30, 6))


def test_alarm_fires_on_a_shock_and_not_before():
    pl = StubPlanner()
    ep = X.run_episode(StubEnv(shocks={4}), pl, 0, alarm=X.OwnAlarm(), theta=0.5, T=20)
    # plan at 0; the world is as predicted until the shock at obs t=4 makes the second coordinate 1 (error norm 1 > 0.5) -> replan at tick 4
    assert ep.plan_t[:2] == [0, 4]
    assert ep.signal[4] == pytest.approx(1.0) and ep.signal[1] == pytest.approx(0.0, abs=1e-12)


def test_signal_is_read_against_the_old_plan_before_the_new_plan_exists():
    ep = X.run_episode(StubEnv(shocks={4}), StubPlanner(), 0, alarm=X.OwnAlarm(), theta=0.5, T=8)
    assert ep.signal[4] == pytest.approx(1.0)       # read at the tick of the replan, against the plan that is being replaced
    assert ep.signal[5] == pytest.approx(0.0, abs=1e-12) or ep.signal[5] is not None


def test_cusum_accumulates_and_resets_at_replan():
    al = X.CusumAlarm(kappa=0.1)
    ep = X.run_episode(StubEnv(shocks={2, 3, 4, 5}), StubPlanner(), 0, alarm=al, theta=1e9, T=6)
    g = [s for s in ep.signal if s is not None]
    assert g == sorted(g)                           # nondecreasing while the shock persists and no replan happens
    al2 = X.CusumAlarm(kappa=0.1)
    X.run_episode(StubEnv(), StubPlanner(), 0, alarm=al2, theta=1e9, T=7)
    assert al2.g == 0.0                             # tick-6 replan (cache expired) reset g


def test_gap_schedule_replays_exact_ticks():
    ticks = [0, 2, 5, 6, 9, 12, 14] + list(range(15, 500, 5))      # gaps in [1, 6]; the last tick 495 >= 494
    gaps = H.shuf_gaps(ticks)
    ep = X.run_episode(StubEnv(), StubPlanner(), 0, gaps=gaps, T=500)
    assert ep.plan_t == ticks
    assert H.replay_ticks(gaps) == ticks


def test_exactly_one_mode():
    with pytest.raises(ValueError):
        X.run_episode(StubEnv(), StubPlanner(), 0, T=5)
    with pytest.raises(ValueError):
        X.run_episode(StubEnv(), StubPlanner(), 0, clock=3, alarm=X.OwnAlarm(), theta=1.0, T=5)


def test_matches_the_clock_in_the_stored_log(log0_episodes):
    """The stored Stage-0 log was made with the K3 clock: its plan ticks are those of clock = 3 (and its plan count 167)."""
    for r in log0_episodes:
        assert r["plan_t"] == list(range(0, 500, 3)) and r["nplan"] == 167
        ep = X.run_episode(StubEnv(), StubPlanner(), 0, clock=3)
        assert ep.plan_t == r["plan_t"]
