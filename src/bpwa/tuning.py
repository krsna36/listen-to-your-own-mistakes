"""Matched-plan tuning: choose each alarm's threshold so that it makes the same number of plans as the comparison arm.

The rule (E91's, reused by every later experiment):

  step 0   run the planner with a fixed clock (K3) and log the alarm's signal; take the candidate thresholds as percentiles of
           that signal (a grid of levels, 0.35 ... 0.80 of the logged values);
  step A   run the alarm at each candidate threshold on a tuning block of episodes and record the mean number of plans;
  select   interpolate the threshold to the TARGET mean plans (178, ~ the K3 clock's 167 + 11): linear in log(threshold) between
           the two bracketing candidates; if no pair brackets the target, one repair step (A2) extends the grid in the direction
           the target lies and the same rule is applied; if it still does not bracket the target the arm is OFF TARGET and is
           reported as such, never silently re-tuned.
  rounding thresholds are rounded to 5 decimals (6 significant for the interpolated ones in the stored grids) and must survive
           a str -> float round trip with no exponent, so a run's setting can be read back exactly.

The tuning episodes are NOT the evaluation episodes (E91: block 50000-50099 tunes, 50100-50199 is a descriptive check, evaluation uses fresh blocks).
Nothing here uses any simulator information beyond the plan counts of the tuning block.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

TARGET = 178                                             # mean plans per episode (experiments/tdmpc2/e103_select.py)
LEVELS = (0.35, 0.45, 0.55, 0.60, 0.65, 0.70, 0.80)      # percentile levels of the step-0 signal (experiments/tdmpc2/e91_select.py::PCT)
SIGNED_ZERO = 1e-9                                       # a signed rung's interpolated |v| below this is set to 0.0 (e103_select.SIGNED_ZERO, as used there)


def pct(xs: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (q in [0, 1]).  Provenance: experiments/tdmpc2/e91_select.py::pct."""
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def candidate_thresholds(step0_signal: Sequence[float], levels: Sequence[float] = LEVELS) -> List[float]:
    """The step-A grid: percentiles of the step-0 signal, rounded to 5 decimals, strictly increasing.

    Provenance: experiments/tdmpc2/e90_select.py::thresholds (the assertions: positive, round-trip, no duplicates).
    """
    th = [round(pct(step0_signal, q), 5) for q in levels]
    if not all(t > 0 and "e" not in str(float(t)) and float(str(float(t))) == t for t in th):
        raise ValueError("a threshold would not round-trip: %s" % th)
    if len(set(th)) != len(th):
        raise ValueError("duplicate thresholds: %s" % th)
    return th


def interpolate(grid: Sequence[Tuple[float, float]], target: float = TARGET, log_scale: bool = True) -> dict:
    """grid = [(threshold, mean plans)].  The threshold interpolated to `target` plans between the two bracketing settings.

    log_scale=True (thresholds > 0): interpolate in log(threshold); False: linear (a signed rung's grid).  Returns
    dict(par, plans_interp, bracket, matched).  matched False means the target lies outside the grid's plan range (OFF TARGET):
    `par` is then the nearest setting and `plans_interp` its plan count.
    Provenance: experiments/tdmpc2/e90_select.py::interpolate (log scale) and e103_select.py::interp (the linear variant for signed grids).
    """
    g = sorted(grid)
    for (s0, n0), (s1, n1) in zip(g, g[1:]):
        if min(n0, n1) <= target <= max(n0, n1):
            w = 0.0 if n1 == n0 else (target - n0) / (n1 - n0)
            v = math.exp(math.log(s0) + w * (math.log(s1) - math.log(s0))) if log_scale else s0 + w * (s1 - s0)
            v = round(v, 5)
            if log_scale and not (v > 0 and "e" not in str(float(v)) and float(str(float(v))) == v):
                raise ValueError("interpolated setting %r would not round-trip" % v)
            return dict(par=v, plans_interp=target, bracket=[[s0, n0], [s1, n1]], matched=True)
    near = min(g, key=lambda x: abs(x[1] - target))
    return dict(par=near[0], plans_interp=near[1], bracket=None, matched=False)


def match(grid_a: Sequence[Tuple[float, float]], grid_a2: Sequence[Tuple[float, float]] = (), target: float = TARGET) -> dict:
    """Step A, then (only if A does not bracket the target) the single repair step A2 added to the grid.

    Provenance: experiments/tdmpc2/e103_select.py::match_one (a2_of: the direction is 'high' when every step-A setting makes more plans than the target).
    """
    ip = interpolate(grid_a, target)
    used_a2 = False
    if not ip["matched"]:
        if not (all(n > target for _, n in grid_a) or all(n < target for _, n in grid_a)):
            raise ValueError("an unbracketed grid must lie on one side of the target")
        ip = interpolate(list(grid_a) + list(grid_a2), target)
        used_a2 = True
    return dict(ip, a2=used_a2, plans=float(target) if ip["matched"] else ip["plans_interp"], on_target=bool(ip["matched"]))


def tune_threshold(env, planner, alarm_factory, tune_eps: Sequence[int], target_plans: float,
                   step0_signal: Sequence[float], levels: Sequence[float] = LEVELS,
                   T: int = 500, hc: int = 6, g_min: int = 1) -> dict:
    """Tune an alarm's threshold theta on `tune_eps` to match `target_plans` mean replans/episode.

    Uses percentiles of `step0_signal` (computed offline from fixed-clock residuals) as candidate thresholds,
    evaluates mean plan counts on `tune_eps`, and log-interpolates to `target_plans` (using no rewards).
    """
    from .executor import run_episode

    cands = sorted(set(round(pct(step0_signal, q), 5) for q in levels if pct(step0_signal, q) > 0))
    if not cands:
        raise ValueError("step0_signal produced no positive candidate thresholds")
    grid = []
    for th in cands:
        plans = [run_episode(env, planner, ep, alarm=alarm_factory(), theta=th, T=T, hc=hc, g_min=g_min).nplan for ep in tune_eps]
        grid.append((float(th), float(sum(plans) / len(plans))))
    res = interpolate(grid, target=target_plans, log_scale=True)
    return dict(theta=float(res["par"]), matched=bool(res["matched"]), grid=grid, bracket=res["bracket"])
