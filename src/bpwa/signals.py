"""Alarm signals: what a cached-plan executor reads at each tick to decide whether to replan.

Notation.  A plan made at tick tau from the plan-time latent z_tau and the cached actions a_tau, a_(tau+1), ...
The planner's own open-loop prediction at plan age m (t = tau + m) is zhat_own(t | tau), obtained by rolling the
planner's latent dynamics forward from z_tau along the cached actions.  The open-loop error vector is

    e_t = z_t - zhat_own(t | tau)            (z_t = the encoder latent of the observation at tick t)

and every alarm below is a scalar function of e_t (and, for the rival, of the rival predictor's error).

    own      ||e||                         the planner's own surprise (event-triggered MPC's deviation)
    blend    ||(1-k) e + k e_rival||       the k-axis; k=0 own, k=1 the accurate rival, k=-1 the "mirror"
    pf       ||V^T e||                     PF-32: the surprise read in 32 persistence directions
    mw       ||M e||                       the full persistence-weighted norm (needs no choice of m)
    cusum    g <- max(0, g + ||e|| - kappa), g = 0 at every replan   (accumulated surprise; classical rival)

All arrays are float64 numpy.  The vectors V (n x m) and M (n x n) are fitted once on signal-free logs
(see :mod:`bpwa.fit`).
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

Array = np.ndarray


def rollout_open_loop(next_fn: Callable[[Array, Array], Array], z0: Array, actions: Array) -> Array:
    """The planner's predictions zhat(tau + k | tau), k = 1..K, from the plan-time latent along the cached actions.

    next_fn(z, a) -> z' is the planner's latent dynamics (one step).  Returns a (K, n) array.
    Provenance: experiments/tdmpc2/e145_run.py::reroll (the 'reroll' arithmetic of e99_run.rung_preds), batch size 1.
    """
    z = np.asarray(z0, dtype=np.float64).reshape(-1)
    out = []
    for a in actions:
        z = np.asarray(next_fn(z, np.asarray(a)), dtype=np.float64).reshape(-1)
        out.append(z)
    return np.stack(out)


def error_vector(z_t: Array, zhat_ref: Array, age: int) -> Optional[Array]:
    """e_t = z_t - zhat_ref[age - 1] at plan age >= 1 (zhat_ref[0] is the age-1 prediction); None at age 0 or past the cache.

    Provenance: experiments/tdmpc2/e145_run.py::signals103 (ages >= 1 only; e = zt[0] - zh[age - 1]).
    """
    if age <= 0 or zhat_ref is None or age - 1 >= len(zhat_ref):
        return None
    return np.asarray(z_t, dtype=np.float64).reshape(-1) - zhat_ref[age - 1]


def own(e: Array) -> float:
    """The planner's own surprise ||e||_2.  Provenance: e99_run.run_ep ('d = float((zt[0] - preds[age - 1]).norm())')."""
    return float(np.linalg.norm(e))


def blend_predictions(zhat_own: Array, zhat_rival: Array, k: float) -> Array:
    """The k-blend of two predicted-latent sequences: zhat_own + k (zhat_rival - zhat_own).

    k = 0 gives own's predictions, k = 1 the rival's, k = -1 the mirror (the rival's displacement reversed), k > 1 amplifies.
    Provenance: experiments/tdmpc2/e106_run.py (the blend rung, section (2) of its docstring) and e99_run.rung_preds (amp).
    """
    return zhat_own + k * (zhat_rival - zhat_own)


def blend(e_own: Array, e_rival: Array, k: float) -> float:
    """||(1 - k) e_own + k e_rival||_2, the surprise of the k-blend (equal to ||z - blend_predictions(...)||).

    Provenance: experiments/tdmpc2/e130_prefreeze.py::sf_signal (the squared form (1-k)^2 |e_own|^2 + 2k(1-k)<e_own, e_rival> + k^2 |e_rival|^2).
    """
    return float(np.linalg.norm((1.0 - k) * np.asarray(e_own) + k * np.asarray(e_rival)))


def mirror(e_own: Array, e_rival: Array) -> float:
    """The mirror alarm, k = -1: ||2 e_own - e_rival||.  Provenance: experiments/tdmpc2/e106_run.py ('k = -1 mirrors')."""
    return blend(e_own, e_rival, -1.0)


def pf(e: Array, V: Array) -> float:
    """PF-m = ||V^T e||_2 with V of shape (n, m) (m = 32 in the paper): the surprise read in the m persistence directions.

    Provenance: experiments/tdmpc2/e145_run.py::vec_of (torch.mv(A, e), A = V^T) and e139_run (PF-32 trigger);
    V is fitted by :func:`bpwa.fit.fit_persistence`.
    """
    p = np.asarray(V, dtype=np.float64).T @ np.asarray(e, dtype=np.float64)
    return float(np.linalg.norm(p))


def pnse(e: Array, M: Array) -> float:
    """Predicted Next-Step Error: PNSE(e) = ||M e||_2 with M the (n x n) ridge lag-1 persistence map."""
    p = np.asarray(M, dtype=np.float64) @ np.asarray(e, dtype=np.float64)
    return float(np.linalg.norm(p))


def mw(e: Array, M: Array) -> float:
    """Backwards-compatible alias for :func:`pnse` (||M e||_2)."""
    return pnse(e, M)


def quadratic(e: Array, Q_half: Array) -> float:
    """General quadratic latent trigger psi_Q(e) = ||Q^(1/2) e||_2 (covers Q = I, Sigma^-1, Q_V, M^T M)."""
    p = np.asarray(Q_half, dtype=np.float64) @ np.asarray(e, dtype=np.float64)
    return float(np.linalg.norm(p))


def adarep_step(d: float, l_hat: float, d_win, l_win, alpha_d: float, alpha_l: float, exp_clip: float = 20.0) -> float:
    """Faithful Algorithm-1 AdaReP score s_t = d_t * exp(alpha_d * mean(d_win) + alpha_l * mean(l_win))."""
    d_win.append(float(d))
    l_win.append(float(l_hat))
    arg = float(np.clip(alpha_d * float(np.mean(d_win)) + alpha_l * float(np.mean(l_win)), -exp_clip, exp_clip))
    return float(d * np.exp(arg))


def cusum_step(g: float, d: float, kappa: float) -> float:
    """One CUSUM update, g <- max(0, g + d - kappa).  Provenance: experiments/tdmpc2/e103_select.py::cusum_step."""
    return max(0.0, g + d - kappa)


def cusum_series(d: Sequence[Optional[float]], replan_before: Sequence[bool], kappa: float) -> list:
    """CUSUM along an episode, g = 0 at every replan.

    d[t]      the planner's own surprise at tick t (None where undefined: plan age 0)
    replan_before[t]  True if the tick-t decision replans, in which case g is reset to 0 AFTER the tick-t signal is read
                      (the new plan's references are set after the decision, as in the frozen loop)
    Returns the list of g read at each tick (None where d is None).
    Provenance: experiments/tdmpc2/e145_run.py::signals103 / plan103 ('cusum': g updated at every tick where d is defined; g = 0 at every replan).
    """
    g, out = 0.0, []
    for dt, rep in zip(d, replan_before):
        if dt is None:
            out.append(None)
        else:
            g = cusum_step(g, dt, kappa)
            out.append(g)
        if rep:
            g = 0.0
    return out


def cusum_from_log(sig_dev: Sequence[Optional[float]], plan_t: Sequence[int], kappa: float) -> list:
    """CUSUM recomputed from a stored episode log (the logged own surprise and the plan ticks), as the CUSUM-PLUMB check does.

    Provenance: experiments/tdmpc2/e145_select.py::cusum_plumb via e103_select.step0_values.
    """
    plans = set(plan_t)
    return cusum_series(sig_dev, [t in plans for t in range(len(sig_dev))], kappa)


def rollout_errors(next_fn: Callable[[Array, Array], Array], Z: Array, A: Array, plan_t: Sequence[int], max_age: int = 3, batched: bool = False) -> Array:
    """Open-loop error vectors E_t = z_t - zhat(t | tau) at plan ages 1..max_age along every plan of an episode.

    Z (T+1, n) encoder latents, A (T, a) executed actions, plan_t the plan ticks.  Row t is NaN where nothing is defined
    (ticks beyond the next plan or beyond max_age).  Returns (T, n); a tick t is at age j = t - tau <= max_age and t <= the next plan tick.
    batched=False calls next_fn(z (n,), a (a,)) once per plan and step; batched=True calls it once per step on all plans together,
    next_fn(Z (P, n), A (P, a)) -> (P, n), as the frozen reconstruction does (same arithmetic, much faster).

    Provenance: analysis/e139_review_work/lat.py::rollout_errors (vectorised over plans).
    """
    T = len(A)
    out = np.full((T, Z.shape[1]), np.nan)
    ps = sorted(plan_t)
    nx = np.array([ps[i + 1] if i + 1 < len(ps) else T for i in range(len(ps))])
    ps = np.array(ps)
    if batched:
        zh = np.asarray(Z[ps], dtype=np.float64)
        for j in range(1, max_age + 1):
            t = ps + j
            ok = (t <= T - 1) & (t <= nx)
            if not ok.any():
                break
            zh = np.asarray(next_fn(zh, A[np.minimum(t - 1, T - 1)]), dtype=np.float64)
            out[t[ok]] = Z[t[ok]] - zh[ok]
        return out
    for tau, n_ in zip(ps, nx):
        zh = np.asarray(Z[tau], dtype=np.float64)
        for j in range(1, max_age + 1):
            t = tau + j
            if not (t <= T - 1 and t <= n_):
                break
            zh = np.asarray(next_fn(zh, A[t - 1]), dtype=np.float64)
            out[t] = Z[t] - zh
    return out


def plan_ages(plan_t: Sequence[int], T: int = 500) -> list:
    """age_t = t - (the last plan tick < t); None before the first plan.  Provenance: analysis/e139_review_work/lat.py::ages (= e94a_select.ages)."""
    out, last, ps = [None] * T, None, set(plan_t)
    for t in range(T):
        out[t] = None if last is None else t - last
        if t in ps:
            last = t
    return out
