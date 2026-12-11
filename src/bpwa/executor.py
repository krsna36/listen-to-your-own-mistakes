"""The cached-plan executor: execute a plan open-loop and replan only when an alarm fires (or the cache runs out).

The loop is independent of any particular world model.  It needs three small interfaces:

    Env      reset(ep) -> obs ;  step(action, t) -> (obs, reward)
    Planner  encode(obs) -> z (1-D) ;  plan(obs, first, prev, shift) -> (actions (K, a), prev, preds (K, n))
             `preds[j]` is the planner's own predicted latent at plan age j + 1 (what its model expects along `actions`)
    Alarm    read(z, age) -> signal or None (None at age 0 / past the cache) ;  on_plan(z_plan, actions, preds) -> None
             `read` is called at EVERY tick with the CURRENT plan's references; `on_plan` sets the NEW plan's references AFTER
             the decision (so a signal never reads the plan that has just been made).

Decision rule (identical to the frozen loop, experiments/tdmpc2/e103_run.py::run_ep, itself e99_run.run_ep's body):

    fire  = age > 0 and signal > theta
    need  = no cache yet  or  age >= cap  or  age >= len(cache)  or  fire
    where cap is the cache horizon HC (6 ticks) for a trigger, the clock period k for a fixed-cadence clock, and
    gaps[(nplan - 1) % len(gaps)] for a replayed schedule (the SHUF arm; the first plan uses gaps[0]).

Provenance of the loop: experiments/tdmpc2/e103_run.py::run_ep and experiments/tdmpc2/e145_run.py::run_ep (byte-exact copies of one body).
The only things this module changes are names: no TD-MPC2, no GPU, no logging of the diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from . import signals as S

HC = 6            # the cache horizon (ticks); the frozen planner default (experiments/tdmpc2/e99_run.py: assert iterations == 6, T.HC)
T_EP = 500        # episode length (ticks) of the DMControl tasks used


class Env(Protocol):
    def reset(self, ep: int) -> np.ndarray: ...
    def step(self, action: np.ndarray, t: int) -> Tuple[np.ndarray, float]: ...


class Planner(Protocol):
    def encode(self, obs: np.ndarray) -> np.ndarray: ...
    def plan(self, obs: np.ndarray, first: bool, prev, shift: int) -> Tuple[np.ndarray, object, np.ndarray]: ...


class Alarm(Protocol):
    def read(self, z: np.ndarray, age: int) -> Optional[float]: ...
    def on_plan(self, z_plan: np.ndarray, actions: np.ndarray, preds: np.ndarray) -> None: ...


# ---------------------------------------------------------------- alarms ----------------------------------------------------------------
@dataclass
class OwnAlarm:
    """||z_t - zhat_own(t | tau)||: the planner's own surprise (experiments/tdmpc2/e99_run.py: 'd')."""
    preds: Optional[np.ndarray] = None

    def read(self, z, age):
        e = S.error_vector(z, self.preds, age)
        return None if e is None else S.own(e)

    def on_plan(self, z_plan, actions, preds):
        self.preds = np.asarray(preds, dtype=np.float64)


@dataclass
class PFAlarm(OwnAlarm):
    """PF-m: ||V^T e|| with V (n x m) fitted once on signal-free logs (experiments/tdmpc2/e145_run.py, kind 'Lpf')."""
    V: Optional[np.ndarray] = None

    def read(self, z, age):
        e = S.error_vector(z, self.preds, age)
        return None if e is None else S.pf(e, self.V)


@dataclass
class PNSEAlarm(OwnAlarm):
    """Predicted Next-Step Error: ||M e_t||_2 with offline lag-1 ridge persistence map M."""
    M: Optional[np.ndarray] = None

    def read(self, z, age):
        e = S.error_vector(z, self.preds, age)
        return None if e is None else S.pnse(e, self.M)


MWAlarm = PNSEAlarm


@dataclass
class QuadraticAlarm(OwnAlarm):
    """General quadratic latent trigger ||Q^(1/2) e_t||_2 (covers Q_V critic gradient, pooled NIS, PNSE)."""
    Q_half: Optional[np.ndarray] = None

    def read(self, z, age):
        e = S.error_vector(z, self.preds, age)
        return None if e is None else S.quadratic(e, self.Q_half)


@dataclass
class NISAlarm(OwnAlarm):
    """Pooled or per-age Normalized Innovation Squared ||Sigma_m^(-1/2) e_t||_2."""
    W: object = None    # ndarray for pooled NIS, or {age: ndarray} for per-age NIS

    def read(self, z, age):
        e = S.error_vector(z, self.preds, age)
        if e is None:
            return None
        if isinstance(self.W, dict):
            m = min(max(int(age), min(self.W)), max(self.W))
            return S.quadratic(e, self.W[m])
        return S.quadratic(e, self.W)


@dataclass
class AdaRePAlarm(OwnAlarm):
    """Faithful Algorithm-1 AdaReP alarm using non-resetting W-step moving averages of mismatch and local Lipschitz."""
    alpha_d: float = 0.0
    alpha_l: float = 0.0
    window: int = 12
    gamma: float = 1e-3
    _z_prev: Optional[np.ndarray] = None
    _a_prev: Optional[np.ndarray] = None
    _d_win: object = None
    _l_win: object = None

    def _init_wins(self):
        if self._d_win is None:
            from collections import deque
            self._d_win = deque(maxlen=self.window)
            self._l_win = deque(maxlen=self.window)

    def read(self, z, age):
        self._init_wins()
        z64 = np.asarray(z, dtype=np.float64).reshape(-1)
        e = S.error_vector(z64, self.preds, age)
        if e is None:
            self._z_prev = z64
            return None
        d = S.own(e)
        if self._z_prev is not None and self._a_prev is not None:
            l_hat = float(np.linalg.norm(z64 - self._z_prev)) / (float(np.linalg.norm(self._a_prev)) + self.gamma)
        else:
            l_hat = 0.0
        self._z_prev = z64
        return S.adarep_step(d, l_hat, self._d_win, self._l_win, self.alpha_d, self.alpha_l)

    def set_prev_action(self, a: np.ndarray) -> None:
        self._a_prev = np.asarray(a, dtype=np.float64).reshape(-1)


@dataclass
class CusumAlarm(OwnAlarm):
    """CUSUM of own's surprise: g <- max(0, g + d - kappa) at every tick where d is defined; g = 0 at every replan.

    The update happens inside read(), as the frozen loop's signals103 does, so read() must be called once per tick.
    Provenance: experiments/tdmpc2/e145_run.py::signals103 / plan103; kappa = the median own surprise on signal-free logs (e145_select.KAPPA = 0.37665).
    """
    kappa: float = 0.37665
    g: float = 0.0

    def read(self, z, age):
        e = S.error_vector(z, self.preds, age)
        if e is None:
            return None
        self.g = S.cusum_step(self.g, S.own(e), self.kappa)
        return self.g

    def on_plan(self, z_plan, actions, preds):
        super().on_plan(z_plan, actions, preds)
        self.g = 0.0


@dataclass
class EMALag1Alarm(OwnAlarm):
    """Zero-fit lag-1 vector smoothing baseline: e_bar_t = 0.5 * (e_t + e_{t-1}), reset to e_t at age 1."""
    _e_prev: Optional[np.ndarray] = None

    def read(self, z, age):
        e = S.error_vector(z, self.preds, age)
        if e is None:
            return None
        e64 = np.asarray(e, dtype=np.float64).reshape(-1)
        if age <= 1 or self._e_prev is None:
            e_bar = e64
        else:
            e_bar = 0.5 * (e64 + self._e_prev)
        self._e_prev = e64
        return float(np.linalg.norm(e_bar))

    def on_plan(self, z_plan, actions, preds):
        super().on_plan(z_plan, actions, preds)
        self._e_prev = None


@dataclass
class BlendAlarm(OwnAlarm):
    """The k-blend of own and a rival predictor of the same latents: ||z_t - (zhat_own + k (zhat_rival - zhat_own))||.

    rival_next(z, a) -> z' is the rival's one-step dynamics; at each plan its rollout from the plan-time latent along the cached
    actions is computed (experiments/tdmpc2/e106_run.py: 'At every plan, from the plan-time latent z0 along the cached actions').
    """
    rival_next: Optional[Callable] = None
    k: float = 0.0
    blend_preds: Optional[np.ndarray] = None

    def read(self, z, age):
        e = S.error_vector(z, self.blend_preds, age)
        return None if e is None else S.own(e)

    def on_plan(self, z_plan, actions, preds):
        super().on_plan(z_plan, actions, preds)
        rv = S.rollout_open_loop(self.rival_next, z_plan, actions)
        self.blend_preds = S.blend_predictions(self.preds, rv, self.k)


# ---------------------------------------------------------------- the loop ----------------------------------------------------------------
@dataclass
class Episode:
    ret: float
    nplan: int
    plan_t: List[int]
    signal: List[Optional[float]] = field(default_factory=list)
    reward: List[float] = field(default_factory=list)
    errors: Optional[np.ndarray] = None


def run_episode(env: Env, planner: Planner, ep: int, alarm: Optional[Alarm] = None, theta: Optional[float] = None,
                clock: Optional[int] = None, gaps: Optional[Sequence[int]] = None, T: int = T_EP, hc: int = HC,
                g_min: int = 1, log_errors: bool = False,
                between_policy: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None) -> Episode:
    """One episode of the cached-plan executor.

    Exactly one of three modes:
      alarm + theta : replan when alarm.read(...) > theta and age >= g_min (or the cache of hc ticks runs out)
      clock = k     : replan every k ticks (the offline fixed cadence)
      gaps          : replay a schedule (the SHUF / PROF arm): plan at t = 0, then after gaps[(nplan - 1) % len(gaps)] ticks
    g_min >= 1 enforces a minimum inter-event time (MIET); g_min = 1 is the unconstrained ET-MPC rule.
    Set log_errors=True to return the (T, d) float64 open-loop residual array (NaN at age 0) in Episode.errors,
    ready to pass straight into :func:`bpwa.fit.fit_pnse`.
    Optional between_policy(obs, z) -> action executes a fast reactive policy prior (e.g., TD-MPC2 pi_0) on
    non-replan ticks (age >= 1) while still monitoring deviation e_t = z_t - zhat_{t|tau} from the planner's
    cached nominal rollout (System-1 + System-2 arbitration).
    """
    if sum(x is not None for x in (alarm, clock, gaps)) != 1:
        raise ValueError("exactly one of alarm, clock, gaps")
    if alarm is not None and theta is None:
        raise ValueError("an alarm needs a threshold theta")
    if g_min < 1:
        raise ValueError("g_min must be >= 1")
    obs = env.reset(ep)
    cache = prev = preds = None
    age, nplan = 0, 0
    plan_t, sig, rew = [], [], []
    err_buf: Optional[np.ndarray] = None
    for t in range(T):
        z = np.asarray(planner.encode(obs), dtype=np.float64).reshape(-1)
        if log_errors:
            if err_buf is None:
                err_buf = np.full((T, z.shape[0]), np.nan, dtype=np.float64)
            if cache is not None and preds is not None and age > 0:
                e_vec = S.error_vector(z, preds, age)
                if e_vec is not None:
                    err_buf[t] = e_vec
        s = alarm.read(z, age) if (alarm is not None and cache is not None) else None
        if clock is not None:
            cap = clock
        elif gaps is not None:
            cap = gaps[(nplan - 1) % len(gaps)] if nplan > 0 else gaps[0]
        else:
            cap = hc
        fire = bool(alarm is not None and age >= g_min and s is not None and s > theta)
        need = cache is None or age >= cap or age >= len(cache) or fire
        sig.append(s)
        if need:
            cache, prev, preds = planner.plan(obs, t == 0, prev, max(age, 1))
            preds = np.asarray(preds, dtype=np.float64)
            age, nplan = 0, nplan + 1
            plan_t.append(t)
            if alarm is not None:
                alarm.on_plan(z, cache, preds)
        if age == 0 or between_policy is None:
            act = np.asarray(cache[age])
        else:
            act = np.asarray(between_policy(obs, z))
        if hasattr(alarm, "set_prev_action"):
            alarm.set_prev_action(act)
        obs, r = env.step(act, t)
        rew.append(float(r))
        age += 1
    return Episode(ret=float(np.sum(rew)), nplan=nplan, plan_t=plan_t, signal=sig, reward=rew, errors=err_buf)
