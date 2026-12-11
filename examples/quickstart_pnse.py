"""End-to-end practitioner quickstart for Predicted Next-Step Error (PNSE).

Runs the complete 4-step deployment workflow in ~1 second on CPU (pure NumPy) on a
minimal world-model control task whose learned latent mixes:
  (1) a low-dimensional physical subspace where model bias + random impulses persist, and
  (2) higher-dimensional transient encoder jitter that self-damps each step.

Swap `_ToyEnv` and `_ToyPlanner` with your own environment and world-model planner
(implementing `encode(obs) -> z` and `plan(obs, first, prev, shift) -> (actions, prev, preds)`).

Run:
    python examples/quickstart_pnse.py
"""
from __future__ import annotations

import numpy as np

from bpwa import (
    OwnAlarm,
    PNSEAlarm,
    fit_pnse,
    norm_alignment_rho,
    pnse,
    run_episode,
    tune_threshold,
)


class _ToyEnv:
    """2-D unstable physical state embedded in a 16-D observation with 14-D transient representation jitter."""

    def __init__(self, d_phys: int = 2, d_jitter: int = 14):
        self.d_phys, self.d_jitter = d_phys, d_jitter

    def reset(self, ep: int) -> np.ndarray:
        self.rng = np.random.default_rng(1000 + ep)
        self.x = self.rng.normal(scale=0.3, size=self.d_phys)
        return self._obs()

    def _obs(self) -> np.ndarray:
        jitter = self.rng.normal(scale=0.65, size=self.d_jitter)
        return np.concatenate([self.x, jitter])

    def step(self, action: np.ndarray, t: int):
        # Unstable physical dynamics + occasional persistent impulse shocks
        shock = self.rng.normal(scale=1.1, size=self.d_phys) if self.rng.random() < 0.08 else 0.0
        self.x = 1.18 * self.x + np.asarray(action, dtype=np.float64) + shock
        reward = -float(np.dot(self.x, self.x))
        return self._obs(), reward


class _ToyPlanner:
    """Simple open-loop planner using a slightly biased latent model (misses the 1.18 instability factor)."""

    def __init__(self, d_phys: int = 2, d_jitter: int = 14, hc: int = 6):
        self.d_phys, self.d_jitter, self.hc = d_phys, d_jitter, hc

    def encode(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(obs, dtype=np.float64)

    def plan(self, obs: np.ndarray, first: bool, prev, shift: int):
        z = self.encode(obs)
        x_hat = z[: self.d_phys].copy()
        actions, preds = [], []
        for _ in range(self.hc):
            # Stabilizing control law under the planner's biased internal model (A_hat = 1.00 * I)
            a = -0.85 * x_hat
            x_hat = 1.00 * x_hat + a
            actions.append(a)
            preds.append(np.concatenate([x_hat, np.zeros(self.d_jitter)]))
        return np.asarray(actions), prev, np.asarray(preds)


def main() -> None:
    T, HC = 120, 6
    env, planner = _ToyEnv(), _ToyPlanner(hc=HC)

    # ---- Step 1: Collect offline fixed-clock logs (zero rewards, zero labels) ----
    fit_eps = [run_episode(env, planner, ep, clock=3, T=T, hc=HC, log_errors=True) for ep in range(40)]
    E_list = [e.errors for e in fit_eps]
    pt_list = [e.plan_t for e in fit_eps]

    # ---- Step 2: Fit lag-1 persistence map M and check offline norm alignment rho_M ----
    fit = fit_pnse(E_list, pt_list, m=2, T=T)
    M = fit["M"]
    rho = norm_alignment_rho(M, E_list)
    print(f"Step 1-2: Fitted M on {fit['n_pairs']} offline pairs | norm alignment rho_M = {rho:.3f}")

    # ---- Step 3: Tune thresholds on disjoint episodes to match ~42 plans/episode ----
    valid_e = np.concatenate([E[~np.isnan(E[:, 0])] for E in E_list], axis=0)
    raw_s0 = [float(np.linalg.norm(v)) for v in valid_e]
    pnse_s0 = [pnse(v, M) for v in valid_e]

    tune_ids = range(100, 130)
    target = 42.0
    th_own = tune_threshold(env, planner, OwnAlarm, tune_ids, target, raw_s0, T=T, hc=HC)["theta"]
    th_pnse = tune_threshold(env, planner, lambda: PNSEAlarm(M=M), tune_ids, target, pnse_s0, T=T, hc=HC)["theta"]
    print(f"Step 3:   Tuned thresholds for ~{target:.0f} plans/ep | theta_own = {th_own:.4f}, theta_pnse = {th_pnse:.4f}")

    # ---- Step 4: Evaluate on fresh test episodes ----
    test_ids = range(200, 300)
    res_every = [run_episode(env, planner, ep, clock=1, T=T, hc=HC) for ep in test_ids]
    res_clock = [run_episode(env, planner, ep, clock=3, T=T, hc=HC) for ep in test_ids]
    res_own = [run_episode(env, planner, ep, alarm=OwnAlarm(), theta=th_own, T=T, hc=HC) for ep in test_ids]
    res_pnse = [run_episode(env, planner, ep, alarm=PNSEAlarm(M=M), theta=th_pnse, T=T, hc=HC) for ep in test_ids]

    print("\nStep 4:   Test evaluation (n = 100 fresh episodes, higher return is better):")
    print(f"  {'Controller':<22} {'Mean Return':>12} {'Mean Plans':>12}")
    print(f"  {'-' * 48}")
    for name, rows in [
        ("Every-step (clock=1)", res_every),
        ("Fixed clock (clock=3)", res_clock),
        ("Raw self-error (Q=I)", res_own),
        ("PNSE (||M e||_2, ours)", res_pnse),
    ]:
        mr = float(np.mean([r.ret for r in rows]))
        mp = float(np.mean([r.nplan for r in rows]))
        print(f"  {name:<22} {mr:>12.2f} {mp:>12.1f}")


if __name__ == "__main__":
    main()
