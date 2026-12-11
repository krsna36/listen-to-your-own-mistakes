"""Fitting the persistence map M and its truncation V from signal-free logs.

The recipe (E139-R, reused unchanged by E145 on a second checkpoint):

 1. Run the planner with NO alarm (a fixed clock) and log observations and executed actions ("signal-free logs").
 2. Encode them, and compute the planner's open-loop error vectors e_t at plan ages 1-3 along each plan
    (:func:`bpwa.signals.rollout_errors`).
 3. Collect consecutive pairs (e_t, e_{t+1}) on the SAME plan, taken at ages 1 and 2 (so the pair is (age a, age a + 1)).
 4. Fit the ridge map  e_{t+1} ~ M e_t,   M^T = (X^T X + lam I)^-1 X^T Y,   lam = 1e-3 * mean ||e||^2   (float64).
 5. V = the top-m right singular vectors of M (columns, 512 x m; m = 32 fixed, never re-chosen).

PF-m = ||V^T e|| and MW = ||M e|| then read the planner's own error in the directions where it persists into the next tick.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

from .signals import plan_ages

RIDGE_REL = 1e-3          # lam = RIDGE_REL * mean ||e||^2 (analysis/e139_review_work/p5_subspace.py::LAM)
PAIR_AGES = (1, 2)        # the first element of a pair is at age 1 or 2 and its successor at age + 1


def persistence_pairs(E_by_episode: Iterable[np.ndarray], plan_t_by_episode: Iterable[Sequence[int]], T: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    """(X, Y): consecutive open-loop errors on the same plan, e_t -> e_{t+1}, with e_t at age 1 or 2.

    E_by_episode: per episode a (T, n) array of error vectors (NaN where undefined, see rollout_errors).
    Provenance: analysis/e139_review_work/p5_subspace.py::pairs (the loop over t in 1..T-2 with ag[t] in (1, 2) and ag[t+1] == ag[t] + 1).
    """
    X, Y = [], []
    for E, plan_t in zip(E_by_episode, plan_t_by_episode):
        ag = plan_ages(plan_t, T)
        for t in range(1, T - 1):
            if ag[t] in PAIR_AGES and ag[t + 1] == ag[t] + 1 and not np.isnan(E[t, 0]) and not np.isnan(E[t + 1, 0]):
                X.append(E[t]); Y.append(E[t + 1])
    return np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)


def ridge_map(X: np.ndarray, Y: np.ndarray, rel: float = RIDGE_REL) -> np.ndarray:
    """M (n x n) with Y ~ X M^T: M = ((X^T X + lam I)^-1 X^T Y)^T, lam = rel * mean over rows of ||x||^2.

    Provenance: analysis/e139_review_work/p8_pf_freeze.py::fitV (the torch.linalg.solve line), in numpy.
    """
    lam = rel * float((X * X).sum(1).mean())
    n = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(n), X.T @ Y).T


def min_principal_cos(A: np.ndarray, B: np.ndarray) -> float:
    """Smallest cosine of the principal angles between span(A) and span(B) (orthonormal columns, SAME shape).

    Provenance: experiments/tdmpc2/e145_fitc.py::min_principal_cos.
    """
    A, B = np.asarray(A), np.asarray(B)
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError("principal angles need two bases of the same shape (%s against %s)" % (A.shape, B.shape))
    return float(np.linalg.svd(A.T @ B, compute_uv=False).min())


def top_right_singular(M: np.ndarray, m: int = 32, subspace_tol: float = 1e-10) -> Tuple[np.ndarray, np.ndarray, str]:
    """(V, S, route): V = the top-m right singular vectors of M as columns (n x m, C order), S all singular values.

    Routes.  'torch': torch.linalg.svd, the registered route (used when torch is installed).  If torch's CPU SVD raises
    LinAlgError (it fails to converge on a matrix with many repeated, exactly-zero singular values; this happened on
    hopper-hop checkpoint 1), the documented fallback 'numpy-fallback' decomposes the SAME matrix with numpy.linalg.svd and
    checks that its top-m subspace equals that of an independent eigendecomposition of M^T M (minimum principal cosine
    >= 1 - subspace_tol, else a ValueError).  Without torch the route is 'numpy' (the same self-check is applied).
    PF = ||V^T e|| depends only on the top-m SUBSPACE, so the basis and signs of repeated directions do not matter.

    Provenance: experiments/tdmpc2/e145_fitc.py::fallback_svd / fit_route; analysis/e139_review_work/p8_pf_freeze.py::fitV (torch route).
    """
    M = np.asarray(M, dtype=np.float64)
    route = "numpy"
    try:
        import torch
        route = "torch"
        try:
            _, S, Vh = (x.numpy() for x in torch.linalg.svd(torch.from_numpy(M)))
        except torch.linalg.LinAlgError:
            route = "numpy-fallback"
            _, S, Vh = np.linalg.svd(M)
    except ImportError:
        _, S, Vh = np.linalg.svd(M)
    V = np.ascontiguousarray(Vh[:m].T)
    if route != "torch":
        W = np.linalg.eigh(M.T @ M)[1][:, ::-1][:, :m]
        c = min_principal_cos(V, W)
        if not c >= 1.0 - subspace_tol:
            raise ValueError("the top-%d subspace is not eigh(M^T M)'s (minimum principal cosine %.15f)" % (m, c))
    return V, S, route


def fit_persistence(E_by_episode, plan_t_by_episode, m: int = 32, T: int = 500) -> dict:
    """Fit the lag-1 ridge persistence map M (PNSE) and its top-m subspace V.  Returns dict(M, V, S, route, n_pairs)."""
    X, Y = persistence_pairs(E_by_episode, plan_t_by_episode, T)
    M = ridge_map(X, Y)
    V, S, route = top_right_singular(M, m)
    return dict(M=M, V=V, S=S, route=route, n_pairs=int(X.shape[0]))


fit_pnse = fit_persistence


def norm_alignment_rho(M: np.ndarray, E_by_episode: Iterable[np.ndarray]) -> float:
    """Offline norm-alignment diagnostic rho_M = corr(||M e||_2, ||e||_2) over valid offline residual vectors.

    Values near 1 indicate that PNSE and raw self-error rank ticks nearly identically on the empirical residual distribution.
    """
    M = np.asarray(M, dtype=np.float64)
    rows = []
    for E in E_by_episode:
        E = np.asarray(E, dtype=np.float64)
        ok = ~np.isnan(E[:, 0])
        if ok.any():
            rows.append(E[ok])
    if not rows:
        raise ValueError("no valid residual vectors to compute norm_alignment_rho")
    X = np.concatenate(rows, axis=0)
    raw = np.linalg.norm(X, axis=1)
    proj = np.linalg.norm(X @ M.T, axis=1)
    if np.std(raw) == 0.0 or np.std(proj) == 0.0:
        return float("nan")
    return float(np.corrcoef(proj, raw)[0, 1])


def fit_nis(E_by_episode: Iterable[np.ndarray], plan_t_by_episode: Optional[Iterable[Sequence[int]]] = None,
            rel: float = RIDGE_REL, per_age: bool = False, ages: Sequence[int] = (1, 2, 3), T: int = 500):
    """Fit regularized inverse square-root covariance W = Sigma^(-1/2) for pooled or per-age NIS whitening."""
    def _inv_sqrt(X):
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[1]
        cov = (X.T @ X) / max(1, X.shape[0])
        lam = rel * float(np.trace(cov)) / n
        vals, vecs = np.linalg.eigh(cov + lam * np.eye(n))
        vals = np.maximum(vals, 1e-12)
        return (vecs * (vals ** -0.5)) @ vecs.T

    if not per_age:
        rows = [np.asarray(E, dtype=np.float64)[~np.isnan(np.asarray(E)[:, 0])] for E in E_by_episode]
        return _inv_sqrt(np.concatenate([r for r in rows if len(r)], axis=0))
    if plan_t_by_episode is None:
        raise ValueError("plan_t_by_episode is required when per_age=True")
    by_age = {int(a): [] for a in ages}
    for E, pt in zip(E_by_episode, plan_t_by_episode):
        E = np.asarray(E, dtype=np.float64)
        ag = plan_ages(pt, T)
        for t in range(1, min(T, len(E))):
            a = ag[t]
            if a in by_age and not np.isnan(E[t, 0]):
                by_age[a].append(E[t])
    return {a: _inv_sqrt(np.asarray(v, dtype=np.float64)) for a, v in by_age.items() if v}


def fit_lag0_covariance(E_by_episode: Iterable[np.ndarray]) -> dict:
    """Fit unregularized lag-0 residual second-moment matrix Sigma and symmetric PSD square root Sigma^(1/2).

    Used for the lag-0 PCA control metric Q = Sigma, scoring psi(e) = ||Sigma^(1/2) e||_2.
    """
    rows = []
    for E in E_by_episode:
        arr = np.asarray(E, dtype=np.float64)
        ok = ~np.isnan(arr[:, 0])
        if ok.any():
            rows.append(arr[ok])
    if not rows:
        raise ValueError("no valid residual rows in E_by_episode")
    X = np.concatenate(rows, axis=0)
    sigma = (X.T @ X) / X.shape[0]
    sigma = 0.5 * (sigma + sigma.T)
    vals, vecs = np.linalg.eigh(sigma)
    vals = np.maximum(vals, 0.0)
    sigma_sqrt = (vecs * np.sqrt(vals)) @ vecs.T
    return {"Sigma": sigma, "Sigma_sqrt": sigma_sqrt, "n_rows": int(X.shape[0])}


def frobenius_cosine_persistence_pca(M: np.ndarray, Sigma: np.ndarray) -> float:
    """Frobenius cosine cos_F(M^T M, Sigma) comparing PNSE's metric to lag-0 principal variance."""
    A = np.asarray(M, dtype=np.float64)
    A = A.T @ A
    B = np.asarray(Sigma, dtype=np.float64)
    na = float(np.linalg.norm(A, ord="fro"))
    nb = float(np.linalg.norm(B, ord="fro"))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.sum(A * B) / (na * nb))


def column_match(Vref: np.ndarray, V: np.ndarray) -> Tuple[float, float]:
    """(minimum principal cosine, max |V sign - Vref|), sign-invariant per column as PF = ||V^T e|| is.

    Provenance: experiments/tdmpc2/e145_fitc.py::ref_match.
    """
    cs = min_principal_cos(Vref, V)
    return cs, float(np.abs(V * np.sign(np.sum(Vref * V, axis=0)) - Vref).max())
