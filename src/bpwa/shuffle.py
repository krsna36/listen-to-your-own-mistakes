"""SHUF replays: separate what an alarm KNOWS from WHEN it fires.

A SHUF arm replays another episode's plan ticks on the planner (a fixed schedule, no alarm): same number of plans and same gap
profile as the alarm, but its timing carries no information about the episode it is replayed on.  For an arm X with return-and-plan
value Y(X) (priced, below), and SHUF_X the replay of X's swap-partner's plan ticks:

    I_X  = Y(X) - Y(SHUF_X)            what the alarm's information adds (its timing tied to the episode vs a shuffled timing)
    J_X  = Y(SHUF_X)                   what its timing pattern alone is worth (gap profile and plan count)
    T6   = Y(own) - Y(X)  =  (I_own - I_X)  +  (J_own - J_X)  =  dI + dJ        (an exact identity; asserted)

dI > 0 says own's alarm carries more information about when to replan than X's; dJ > 0 that its timing pattern (regularity, where
the plans fall) is better in itself.  The mechanism label of the paper (INFORMATION-DRIVEN / TIMING-DRIVEN / BOTH) is read from the
intervals of dI, dJ and dI - dJ by :func:`label`.

Pairs.  The evaluation block is split into swap pairs (2k, 2k + 1): episode 2k replays 2k+1's ticks and vice versa
(experiments/tdmpc2/e121_select.py::partner), so SHUF has the same plan counts as the alarm arm overall.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

HC = 6
T_EP = 500


def partner(ep: int, ep0: int) -> int:
    """Swap-pair derangement 2k <-> 2k + 1 counted from the block's first episode ep0.  Provenance: e121_select.py::partner."""
    return ep + 1 if (ep - ep0) % 2 == 0 else ep - 1


def check_schedule(ticks: Sequence[int], T: int = T_EP, hc: int = HC) -> List[int]:
    """A schedule is plan ticks starting at 0, strictly increasing, every gap in [1, hc], the last tick >= T - hc (the cache never expires after it).

    Returns the gaps.  Provenance: experiments/tdmpc2/e93_select.py::check_schedule.
    """
    g = [b - a for a, b in zip(ticks, ticks[1:])]
    if not (ticks and ticks[0] == 0 and all(1 <= x <= hc for x in g) and T - hc <= ticks[-1] < T):
        raise ValueError("bad schedule")
    return g


def shuf_gaps(ticks: Sequence[int], hc: int = HC) -> tuple:
    """The gap tuple that replays `ticks` exactly under the gap-schedule mode: the inner gaps plus a final hc that is never reached.

    Provenance: experiments/tdmpc2/e121_select.py::shuf_tuple (E93's gaps_str).
    """
    return tuple(check_schedule(ticks, hc=hc)) + (hc,)


def replay_ticks(gaps: Sequence[int], T: int = T_EP, cap: int = HC) -> List[int]:
    """The plan ticks the executor makes under a gap schedule: plan at t = 0, then at the first tick where age >= gaps[(nplan - 1) % len(gaps)] or age >= cap.

    An offline model of the loop (tests check it against :func:`bpwa.executor.run_episode`).  Provenance: experiments/tdmpc2/e121_select.py::replay_ticks.
    """
    ticks, n, age = [0], 1, 1
    for t in range(1, T):
        if age >= gaps[(n - 1) % len(gaps)] or age >= cap:
            ticks.append(t)
            n += 1
            age = 0
        age += 1
    return ticks


def prof_schedule(ticks_by_episode: Sequence[Sequence[int]], T: int = T_EP, hc: int = HC) -> List[int]:
    """Deterministic profile clock PROF_X matching empirical marginal firing probabilities via centered round-half-up thresholding.

    Places the j-th replan (j = 1 .. floor(S(T-1) + 0.5)) at the first tick t where S(t) >= j - 0.5,
    guaranteeing at most one replan per tick and inter-event intervals in [1, hc].
    """
    if not ticks_by_episode:
        raise ValueError("ticks_by_episode must be non-empty")
    counts = np.zeros(T, dtype=np.float64)
    for ticks in ticks_by_episode:
        for t in ticks:
            if 0 <= t < T:
                counts[t] += 1.0
    p_bar = counts / float(len(ticks_by_episode))
    S = np.cumsum(p_bar)
    n_prof = int(np.floor(S[-1] + 0.5))
    sched = []
    for j in range(1, n_prof + 1):
        idx = int(np.searchsorted(S, j - 0.5, side="left"))
        if idx < T:
            sched.append(idx)
    check_schedule(sched, T=T, hc=hc)
    return sched


def price(ret: np.ndarray, nplan: np.ndarray, s: float, c_chk: float = 0.0) -> np.ndarray:
    """Priced value T = return - s * (plans + c_chk), per episode; s = local periodic-clock slope, c_chk = check overhead in plan-eqs."""
    return np.asarray(ret, float) - s * (np.asarray(nplan, float) + float(c_chk))


def split(T_own: np.ndarray, T_shuf_own: np.ndarray, T_x: np.ndarray, T_shuf_x: np.ndarray) -> Dict[str, float]:
    """The information split from per-episode priced values of the four arms (arrays over the same episodes).

    Returns dict(T6, I_own, I_x, dI, dJ, D): T6 = own - X; dI = I_own - I_X; dJ = SHUF_own - SHUF_X; D = dI - dJ.
    Provenance: experiments/tdmpc2/e130_analyse.py::derive (dI, dJ, D; 'own - mirror = dI + dJ asserted in every draw').
    """
    m = lambda a: float(np.mean(a))
    I_own, I_x = m(T_own) - m(T_shuf_own), m(T_x) - m(T_shuf_x)
    dI, dJ = I_own - I_x, m(T_shuf_own) - m(T_shuf_x)
    T6 = m(T_own) - m(T_x)
    if abs(T6 - (dI + dJ)) > 1e-9 * max(1.0, abs(T6)):
        raise AssertionError("T6 != dI + dJ")
    return dict(T6=T6, I_own=I_own, I_x=I_x, dI=dI, dJ=dJ, D=dI - dJ)


def label(T: dict, dI: dict, dJ: dict, D: dict, mirror: bool = False) -> str:
    """The registered mechanism label from 95% intervals (each a dict with 'lo' and 'hi').

    mirror=False reads the rule for T = own - X > 0 (own is the better alarm): OPPOSED if dI and dJ are significant with opposite signs;
    INFORMATION-DRIVEN iff LB(dI) > 0 and LB(D) > 0; TIMING-DRIVEN iff LB(dJ) > 0 and UB(D) < 0; BOTH iff both LBs > 0; else UNRESOLVED.
    mirror=True is the same rule with signs reversed, for T = own - X < 0 (X is the better alarm, E130/E139-R/E145 'mirror form').
    Provenance: experiments/tdmpc2/e130_analyse.py::dec_mirror (mirror form) and e125_analyse.dec_label (the own-better form, by sign reversal).
    """
    flip = (lambda s: dict(lo=-s["hi"], hi=-s["lo"])) if not mirror else (lambda s: s)
    T, dI, dJ, D = flip(T), flip(dI), flip(dJ), flip(D)
    # after flipping, the "mirror form" applies: the better arm's advantage is negative
    opposed = (dI["hi"] < 0 and dJ["lo"] > 0) or (dI["lo"] > 0 and dJ["hi"] < 0)
    if T["hi"] < 0:
        if opposed:
            return "OPPOSED"
        if dI["hi"] < 0 and D["hi"] < 0:
            return "INFORMATION-DRIVEN"
        if dJ["hi"] < 0 and D["lo"] > 0:
            return "TIMING-DRIVEN"
        if dI["hi"] < 0 and dJ["hi"] < 0:
            return "BOTH"
        return "UNRESOLVED"
    return "OPPOSED" if opposed else "NOT DECOMPOSED"
