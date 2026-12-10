"""Statistics used by the registered analyses: a paired swap-pair bootstrap, the exact sign test, random-effects pooling
(DerSimonian-Laird and REML, with Hartung-Knapp-Sidik-Jonkman intervals and prediction intervals), an equivalence (TOST) check
and the standardised effect d_z.

Provenance
  pair_bootstrap, summ    experiments/tdmpc2/e130_analyse.py::boot / experiments/tdmpc2/e123_analyse.py::summ (and q2)
  sign_test, fixed_effect, dl_tau2, reml_*, i2, re_given, re_model, synth    experiments/tdmpc2/e137_synthesis.py (frozen, md5 a69bb585...)
  dz                      experiments/tdmpc2/e137_synthesis.py::add_dz
  equivalent, tost_p      experiments/tdmpc2/e129_analyse.py::equivalent (the 90%-interval form of TOST, delta given by the registration)
All inputs are plain numpy arrays; nothing here knows about worlds, planners or alarms.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
from scipy import stats as sps

# ---------------------------------------------------------------- the paired swap-pair bootstrap ----------------------------------------------------------------
CHUNK = 500


def pair_bootstrap(vectors: Dict[str, np.ndarray], n_boot: int, rng: np.random.Generator) -> tuple:
    """Joint bootstrap over swap pairs.

    vectors: {name: per-episode vector of even length 2P}; episodes 2k and 2k+1 form a swap pair (the SHUF partners), and a pair is the
    resampling unit, so a pair's two episodes always travel together.  One pair-count matrix per chunk is applied to EVERY vector, so
    contrasts between arms are paired.  Returns ({name: point sum}, {name: draws of the resampled sum (n_boot,)}).
    Sums, not means: a statistic is derived from the sums (mean = sum / N), so ratios and differences keep the pairing.
    Provenance: experiments/tdmpc2/e130_analyse.py::boot (N_BOOT = 100000, CHUNK = 500, rng = SeedSequence(1, spawn_key=(130, fam))).
    """
    names = sorted(vectors)
    L = len(vectors[names[0]])
    if L % 2 or any(len(vectors[k]) != L for k in names):
        raise ValueError("all vectors need the same even length")
    P = L // 2
    Xp = np.array([np.asarray(vectors[k], float)[0::2] + np.asarray(vectors[k], float)[1::2] for k in names])
    pts = {k: float(Xp[i].sum()) for i, k in enumerate(names)}
    out = np.empty((n_boot, len(names)))
    for s0 in range(0, n_boot, CHUNK):
        c = min(CHUNK, n_boot - s0)
        idx = rng.integers(0, P, (c, P))
        C = np.bincount((np.arange(c)[:, None] * P + idx).ravel(), minlength=c * P).reshape(c, P).astype(float)
        out[s0:s0 + c] = C @ Xp.T
    return pts, {k: out[:, i] for i, k in enumerate(names)}


def q2(draws) -> tuple:
    """The 95% percentile interval (numpy quantile .025 / .975).  Provenance: e123_analyse.py::q2."""
    lo, hi = np.quantile(draws, [.025, .975])
    return float(lo), float(hi)


def summ(point: float, draws) -> dict:
    """point, the 95% percentile interval, the 90% interval, the SE (the draws' SD) and MDE80 = (1.96 + 0.8416) SE.

    Non-finite draws (a ratio with a zero denominator) are dropped and COUNTED.  Provenance: e123_analyse.py::summ (+ e129_analyse for the 90% interval).
    """
    dr = np.asarray(draws, float)
    bad = ~np.isfinite(dr)
    nb = int(bad.sum())
    if nb:
        dr = dr[~bad]
    if dr.size < 2:
        nan = float("nan")
        return dict(point=float(point), lo=nan, hi=nan, lo90=nan, hi90=nan, se=nan, mde=nan, n_nonfinite=nb)
    lo, hi = q2(dr)
    l90, h90 = np.quantile(dr, [.05, .95])
    se = float(np.std(dr, ddof=1))
    return dict(point=float(point), lo=lo, hi=hi, lo90=float(l90), hi90=float(h90), se=se, mde=float((1.959964 + 0.841621) * se), n_nonfinite=nb)


def contrast(ret_a, nplan_a, ret_b, nplan_b, s: float, n_boot: int = 20000, seed: int = 1) -> dict:
    """The priced paired contrast T(a) - T(b), T = return - s x plans, with a swap-pair bootstrap interval.

    ret_*, nplan_* are per-episode vectors on the same episodes in the same order (pairs 2k, 2k+1 adjacent).
    This is the primary statistic of every comparison in the paper (e.g. own - PF-32 at s_k).
    """
    d = (np.asarray(ret_a, float) - s * np.asarray(nplan_a, float)) - (np.asarray(ret_b, float) - s * np.asarray(nplan_b, float))
    rng = np.random.default_rng(seed)
    pts, dr = pair_bootstrap({"d": d}, n_boot, rng)
    n = len(d)
    return summ(pts["d"] / n, dr["d"] / n)


# ---------------------------------------------------------------- the exact sign test ----------------------------------------------------------------
def sign_test(points) -> dict:
    """The exact two-sided sign test on the number of points > 0 (zeros dropped): p = min(1, 2 P(X >= max(x, n - x))), X ~ Bin(n, 1/2).

    Provenance: experiments/tdmpc2/e137_synthesis.py::sign_test.  16 positive of 16 gives p = 2 / 2^16 = 3.0517578125e-05.
    """
    pts = [float(x) for x in points]
    pos = sum(1 for x in pts if x > 0)
    neg = sum(1 for x in pts if x < 0)
    n = pos + neg
    if n == 0:
        return dict(n=0, positive=0, negative=0, zeros=len(pts), p=1.0)
    m = max(pos, neg)
    tail = sum(math.comb(n, j) for j in range(m, n + 1)) / 2.0 ** n
    return dict(n=n, positive=pos, negative=neg, zeros=len(pts) - n, p=min(1.0, 2.0 * tail))


# ---------------------------------------------------------------- random-effects pooling ----------------------------------------------------------------
def _arr(y, v):
    y, v = np.asarray(y, float), np.asarray(v, float)
    if y.ndim != 1 or y.shape != v.shape or len(y) < 1 or not np.all(np.isfinite(y)) or not np.all(v > 0):
        raise ValueError("y and v must be equal-length finite vectors with v > 0")
    return y, v


def fixed_effect(y, v) -> dict:
    y, v = _arr(y, v)
    w = 1.0 / v
    mu = float((w * y).sum() / w.sum())
    return dict(mu=mu, se=float(math.sqrt(1.0 / w.sum())), Q=float((w * (y - mu) ** 2).sum()), df=len(y) - 1)


def dl_tau2(y, v) -> float:
    """DerSimonian-Laird: max(0, (Q - (k - 1)) / (sum w - sum w^2 / sum w))."""
    y, v = _arr(y, v)
    k = len(y)
    if k < 2:
        return 0.0
    w = 1.0 / v
    Q = fixed_effect(y, v)["Q"]
    C = w.sum() - (w * w).sum() / w.sum()
    return float(max(0.0, (Q - (k - 1)) / C))


def reml_ll(t, y, v) -> float:
    """The restricted log-likelihood (constant dropped): -1/2 [sum log(v + t) + log(sum w) + sum w (y - mu_w)^2], w = 1 / (v + t)."""
    w = 1.0 / (v + t)
    sw = w.sum()
    mu = (w * y).sum() / sw
    return float(-0.5 * (np.log(v + t).sum() + math.log(sw) + (w * (y - mu) ** 2).sum()))


def reml_score(t, y, v) -> float:
    """d ll / d tau^2 = 1/2 [sum w^2 (y - mu)^2 - sum w + sum w^2 / sum w]."""
    w = 1.0 / (v + t)
    sw = w.sum()
    mu = (w * y).sum() / sw
    return float(0.5 * ((w * w * (y - mu) ** 2).sum() - sw + (w * w).sum() / sw))


def reml_info(t, v) -> float:
    w = 1.0 / (v + t)
    sw = w.sum()
    s2 = (w * w).sum()
    return float(0.5 * (s2 - 2.0 * (w ** 3).sum() / sw + (s2 / sw) ** 2))


def reml_grid(y, v, n: int = 4001) -> float:
    """The bounded 1-D maximisation: restricted likelihood on tau^2 in {0} U a log grid up to 100 x (var(y) + max v), then golden-section refinement."""
    y, v = _arr(y, v)
    up = 100.0 * (float(np.var(y)) + float(v.max())) + 1e-12
    g = np.concatenate([[0.0], np.geomspace(up * 1e-12, up, n - 1)])
    ll = np.array([reml_ll(t, y, v) for t in g])
    i = int(np.argmax(ll))
    a, b = g[max(0, i - 1)], g[min(len(g) - 1, i + 1)]
    r = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - r * (b - a), a + r * (b - a)
    for _ in range(200):
        if reml_ll(c, y, v) > reml_ll(d, y, v):
            b = d
        else:
            a = c
        c, d = b - r * (b - a), a + r * (b - a)
    return float(max([g[i], 0.5 * (a + b)], key=lambda t: reml_ll(t, y, v)))


def reml_tau2(y, v, tol: float = 1e-12, maxiter: int = 500) -> tuple:
    """REML tau^2 >= 0: Fisher scoring from the DL value with step halving, CHECKED against the bounded 1-D maximisation; the higher restricted likelihood wins."""
    y, v = _arr(y, v)
    if len(y) < 2:
        return 0.0, dict(method="k < 2", score=None, iterations=0)
    t = dl_tau2(y, v)
    it = 0
    for it in range(1, maxiter + 1):
        I = reml_info(t, v)
        step = reml_score(t, y, v) / I if I > 0 else 0.0
        tn = max(0.0, t + step)
        h = 0
        while reml_ll(tn, y, v) < reml_ll(t, y, v) - 1e-14 * (1.0 + abs(reml_ll(t, y, v))) and h < 60:
            step *= 0.5
            tn = max(0.0, t + step)
            h += 1
        done = abs(tn - t) <= tol * max(1.0, t)
        t = tn
        if done:
            break
    tg = reml_grid(y, v)
    best = t if reml_ll(t, y, v) >= reml_ll(tg, y, v) else tg
    return float(best), dict(method="Fisher scoring" if best == t else "bounded 1-D maximisation", iterations=it, ll=reml_ll(best, y, v))


def i2(y, v, tau2) -> tuple:
    """(I^2 from Q (Higgins-Thompson), I^2 = tau^2 / (tau^2 + s^2) with s^2 = (k - 1) sum w / ((sum w)^2 - sum w^2))."""
    y, v = _arr(y, v)
    k = len(y)
    if k < 2:
        return None, None
    w = 1.0 / v
    Q = fixed_effect(y, v)["Q"]
    s2 = (k - 1) * w.sum() / (w.sum() ** 2 - (w * w).sum())
    return (float(max(0.0, (Q - (k - 1)) / Q)) if Q > 0 else 0.0), float(tau2 / (tau2 + s2))


def re_given(y, v, tau2, level: float = 0.95) -> dict:
    """The random-effects mean at a given tau^2: mu, its conventional SE, the HKSJ interval (t, k - 1 df), the prediction interval (t, k - 2 df)."""
    y, v = _arr(y, v)
    k = len(y)
    w = 1.0 / (v + tau2)
    sw = w.sum()
    mu = float((w * y).sum() / sw)
    se = float(math.sqrt(1.0 / sw))
    out = dict(k=k, tau2=float(tau2), mu=mu, se=se)
    if k >= 2:
        q = float((w * (y - mu) ** 2).sum() / (k - 1))
        se_hk = float(math.sqrt(q / sw))
        t1 = float(sps.t.ppf(0.5 + level / 2.0, k - 1))
        out.update(hk_scale=q, se_hk=se_hk, t_hk=t1, hk=(mu - t1 * se_hk, mu + t1 * se_hk),
                   hk_p=float(2.0 * sps.t.sf(abs(mu) / se_hk, k - 1)) if se_hk > 0 else None)
    if k >= 3:
        t2 = float(sps.t.ppf(0.5 + level / 2.0, k - 2))
        hw = t2 * math.sqrt(tau2 + se * se)
        out.update(t_pi=t2, pi=(mu - hw, mu + hw), pi_defined=True)
    else:
        out.update(pi=None, pi_defined=False)
    return out


def re_model(y, v, method: str) -> dict:
    """DL or REML random-effects model with HKSJ and the prediction interval."""
    y, v = _arr(y, v)
    if method == "DL":
        t = dl_tau2(y, v)
    elif method == "REML":
        t, _ = reml_tau2(y, v)
    else:
        raise ValueError(method)
    out = re_given(y, v, t)
    a, b = i2(y, v, t)
    fe = fixed_effect(y, v)
    out.update(method=method, tau=float(math.sqrt(t)), I2_Q=a, I2=b, Q=fe["Q"], Q_df=fe["df"])
    return out


def dz(point: float, se: float, paired_sd: float) -> tuple:
    """The standardised effect d_z = mean / SD of the per-id paired differences (ddof 1) and SE(d_z) = SE / SD.

    Provenance: experiments/tdmpc2/e137_synthesis.py::add_dz.  POSITIVE = own is the better alarm.
    """
    return point / paired_sd, se / paired_sd


# ---------------------------------------------------------------- equivalence ----------------------------------------------------------------
def equivalent(s: dict, delta: float) -> bool:
    """Interval-inclusion TOST: the 90% interval lies inside [-delta, +delta] (the two one-sided 5% tests both reject).  Provenance: e129_analyse.py::equivalent."""
    return bool(s["lo90"] >= -delta and s["hi90"] <= delta)


def tost_p(point: float, se: float, delta: float) -> float:
    """The TOST p-value under a normal approximation: max of the two one-sided p-values for H0: |effect| >= delta."""
    p_lo = float(sps.norm.sf((point + delta) / se))      # H0: effect <= -delta
    p_hi = float(sps.norm.cdf((point - delta) / se))     # H0: effect >= +delta
    return max(p_lo, p_hi)
