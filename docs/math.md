# Mathematics

The statements below are the ones the paper uses (Section "An account", `sec:account`). They are short; where a claim is *exact* it says so, where it is a *model* it says what is
assumed. Nothing here is a theorem about the closed-loop planner: the link from the quantities below to the value of replanning is an assumption (Section 6).

## 0. Setting

A plan is made at tick `tau` with plan-time information `F_plan` (the latent `z_tau` and the cached actions). At plan age `m`, the planner's open-loop error is

```
e = z_t - zhat_own(t | tau) = mu + eta,        mu = E[e | F_plan],   eta = e - mu.
```

`mu` is the **drift**: the part of the error that was predictable when the plan was made. `eta` is the **innovation**. An alarm reads a scalar function of an error vector (here a norm).

## 1. Proposition A (projection; exact)

**Statement.** For every `F_plan`-measurable correction `delta`,

```
E||e - delta||^2 = E||eta||^2 + E||mu - delta||^2 .
```

The most accurate predictor that uses plan-time information sets `delta = mu`; its error is `eta`, which is orthogonal in the mean to every plan-time quantity, the planner's own future drift included.

**Proof.** `e - delta = eta + (mu - delta)`; `E[eta | F_plan] = 0` and `mu - delta` is `F_plan`-measurable, so the cross term `2 E<eta, mu - delta> = 2 E<E[eta | F_plan], mu - delta> = 0`. QED.

**Reading.** This is the orthogonality property of least-squares prediction (optimal innovations are white). A predictor trained for accuracy approximates the projection: it removes `mu`
from its error. On hopper-hop checkpoint 2 the fine-tuned error is nearly orthogonal to its own correction (normalised inner product -0.012) while removing 51% of own's error energy.
Proposition A does **not** make the accurate alarm uninformative (an alarm reads a norm, and `||eta||` can still carry predictable variance); it says accuracy training removes from the
alarm's signal the component on which a cached plan's predictable staleness depends. Whether that matters is quantitative.

## 2. Proposition B (a minimal model)

**Assumptions.** `mu, eta in R^n` independent isotropic Gaussians, `r = sigma_eta^2 / sigma_mu^2`. The fine-tuned correction learns the drift (`d ~ mu`), so the alarm at
blend `k` reads `||w mu + eta||^2` with `w = 1 - k` (own `w = 1`; fine-tuned `w = 0`; mirror `w = 2`; accuracy twin `w = -1`; drift-dominated `k = -4`, `w = 5`). The value of
replanning at the tick is `V = ||lambda mu + a eta + xi||^2` with `xi` independent noise and `kappa = lambda / a` the **drift share**. Each alarm fires on the top fraction `q` of its own signal.

**Statement.** The value captured at the matched rate is `C_0 + B_q g(w)` with `B_q > 0`, a floor `C_0` independent of `w`, and

```
g(w) = (w kappa + r)^2 / (w^2 + r).
```

Consequently:

1. own (`w = 1`) beats the most accurate predictor (`w = 0`) iff `kappa > sqrt(r^2 + r) - r`, a threshold below 1/2 for every `r`;
2. the best alarm on the axis is `w* = kappa`, so own is optimal iff `kappa = 1` (event-triggered MPC's centring on its own nominal);
3. of two equally accurate alarms `w` and `-w`, the one aligned with the drift wins iff `kappa > 0`;
4. for `kappa >= 1/2`, no alarm on the axis beats own by more than `r` times own's margin over the most accurate predictor.

**Proof sketch** (Gaussian conditioning plus a chi-square invariance; the paper's appendix `app:proof` has the constants). Per coordinate let `s = w mu + eta` be the alarm's signal. Regressing
`lambda mu + a eta` on `s` gives slope `beta = a (w kappa + r) / (w^2 + r)`, so `E[V | s] = beta^2 ||s||^2 + R`, where the remainder `R` is the unexplained variance (plus the noise `xi`). The alarm fires on the top fraction
`q` of `||s||^2`, a set that does not depend on the scale of `s`; `||s||^2` is a scaled chi-square with `n` degrees of freedom, so `E[||s||^2 1_fire] = n Var(s) c_q` with `c_q > q` depending only on `q` and `n`
(the invariance). The value captured on the fired set is then `q x (total variance of V)` (independent of `w`: the floor `C_0`) plus `n beta^2 Var(s) (c_q - q)`, and
`beta^2 Var(s) = a^2 sigma_mu^2 (w kappa + r)^2 / (w^2 + r)`, i.e. `B_q g(w)` with `B_q = n a^2 sigma_mu^2 (c_q - q) > 0`.
The consequences are elementary: (1) is `g(1) > g(0)` with `g(0) = r`, i.e. `(kappa + r)^2 > r (1 + r)`; (2) `g'(w) = 2 r (w kappa + r)(kappa - w) / (w^2 + r)^2`, zero at `w = kappa` (and a minimum of 0 at `w kappa = -r`), with `g(kappa) = kappa^2 + r`;
(3) `g(w) - g(-w) = 4 w kappa r / (w^2 + r)`, of the sign of `w kappa`; (4) compares `g(kappa) = kappa^2 + r`, `g(1)` and `g(0) = r` directly (the paper's appendix gives the bound; it is not re-derived here).

**What the model explains.** Corollary (1) makes "own beats a more accurate predictor" the generic case: for `r` between 0.5 and 4.6 it needs only `kappa > 0.37-0.48`. That part is close to definitional, and the paper says so. The content beyond
the projection is the ordering: the mirror wins iff `kappa > 1.37-1.45`; the `k = -4` alarm iff `kappa > 1.78-2.21`; a self-trigger that reads only the plan-time disagreement beats the measurement-based
alarm iff `kappa > 1 + sqrt(1 + r)`, that is 2.2-3.4. Fitted to closed-loop rungs `kappa` is about 10 on hopper-hop ck2, 0.5-1.5 on walker-run and 1.6 on hopper-hop ck1.

**What it does not.** `kappa` is a shape parameter fitted from closed-loop rungs; estimated from signal-free logs it is 1.05-2.1 times lower, so on PlaNet the model gives no sign for the mirror or the drift-dominated alarm.
Without the floor `C_0` the model contradicts the measured information split (it would keep about 2% of own's information for the fine-tuned predictor, against about 49% measured). Isotropy is unlikely in a learned
latent, so sizes are not robust even where signs are; the model is static and Euclidean; and the link from the next-tick forecast to closed-loop value is assumed. It explains signs and order, not sizes.

## 3. The split identity

For arms `own` and `X` with SHUF replays, `T6 = Y(own) - Y(X)`, `I_A = Y(A) - Y(SHUF_A)`, `dI = I_own - I_X`, `dJ = Y(SHUF_own) - Y(SHUF_X)`:

```
dI + dJ = [Y(own) - Y(SHUF_own)] - [Y(X) - Y(SHUF_X)] + Y(SHUF_own) - Y(SHUF_X) = Y(own) - Y(X) = T6 .
```

This telescopes and holds for every resample of the bootstrap, so the split needs no model. `dJ` is itself `dJ_gap + dJ_plans`, the gap-profile part and the priced plan-count mismatch of the replays.
`tests/test_tuning_shuffle.py` asserts it on random data; `scripts/reproduce_tables.py` recomputes it on the registered E145 records.

## 4. Pricing

With the clock chord `s_k` (return lost per plan skipped, between two clock cadences), `T = return - s_k x plans`. If `X` makes `dn = N_own - N_X` more plans than the comparison, an unpriced return contrast
is biased by about `s_k dn`; the priced contrast removes it to first order. The registered primary reading is at `s_k`, with `2 s_k` and the unpriced reading as sensitivities. `s_k` is a property of the cell (task, checkpoint),
measured from the K3 and K2 clocks; it is not a model parameter.

## 5. Why drift makes an alarm regular (and the accurate alarm irregular)

The drift grows with plan age: `||mu||` is the open-loop error accumulating along the cached rollout, a systematic bias that increases with the horizon (`E||mu_m||` is increasing in `m` for a model whose one-step bias compounds),
while the innovation `eta` is, by Proposition A, orthogonal to plan-time quantities and does **not** accumulate in that way. An alarm that reads mostly drift (`||w mu + eta||` with `w` large) therefore crosses a fixed threshold at an
age that depends mainly on `mu`, a smooth increasing function of the plan age: its inter-replan gaps are nearly deterministic, a clock-like rhythm. An alarm that reads mostly innovation (the accurate predictor, `w ~ 0`) crosses a fixed
threshold when a noise spike arrives, at random: its gaps are geometric-like, with larger variance for the same mean. This is the account's *timing* link (accuracy -> irregularity), tested prospectively as
E146 (12 of 12 TD-MPC2 cells, the accurate alarm's gap variance larger) and described, not licensed, as an explanation of the timing channel: the link "irregularity explains the timing channel" is refuted on TD-MPC2 walker-run (E124 TD) and shown on PlaNet (E124 PN).

*This section is an argument, not a theorem:* it uses monotone growth of the drift with age (observed in the logs) and the orthogonality of Proposition A; a quantitative gap-variance law is not claimed.

## 6. The fits of M and V (ridge and SVD)

Collect pairs `(x_i, y_i) = (e_t, e_{t+1})` on the same plan with `e_t` at age 1 or 2 from signal-free logs, `X, Y in R^{N x n}` (`N = 49,800` on hopper ck2's train split of 150 episodes). The ridge map is

```
M^T = argmin_B ||Y - X B||_F^2 + lam ||B||_F^2 = (X^T X + lam I)^-1 X^T Y,       lam = 1e-3 x mean_i ||x_i||^2,
```

so `e_{t+1} ~ M e_t`: `M` is the best linear one-step **persistence** of the planner's open-loop error. Its singular directions `v_i` with large `s_i` are the latent directions in which an error at age `a`
grows into age `a + 1`. `V = [v_1 ... v_32]` is the top-32 right singular subspace (singular values on ck2: `S[0:6] = 13.02, 6.95, 4.77, 4.15, 3.83, 3.62`; `S[31] = 1.7155 > S[32] = 1.6552`; the top-32 share of `sum s^2` is 0.749).
`MW = ||M e||` weights the directions by `s_i`; `PF-32 = ||V^T e||` truncates to the persistent subspace. `M` and `V` are fitted **once**, on signal-free logs, and frozen: no episode run with an alarm enters the fit.
Registered gaps to remember: `m = 32` was frozen, not tuned; `MW` needs no `m`.

## 7. Assumptions, stated plainly

* **A1 (value proxy).** The static statistics (SF's `G`, and the persistence reading) assume next-tick error is a proxy for the value of replanning. The registry says "still ASSUMED"; the closed-loop tests are what check it.
* **A2 (isotropy and Gaussianity)** in Proposition B: unlikely in a learned latent; signs and ordering, not sizes, are claimed.
* **A3 (Euclidean norm).** Every alarm reads an `l2` norm of a latent difference; a different metric on the latent is outside the claims.
* **A4 (one-step persistence).** `M` is a one-step linear map fitted on ages 1-2; it is not the horizon-integrated, cost-weighted trigger of the classical literature.
* **A5 (signal-free fit).** `M`, `V` and `kappa` are estimated from logs of the planner running with a clock; they are valid to the extent the alarm-controlled state distribution resembles the clock's.
* **A6 (matched plans, priced).** All comparisons are at a matched number of plans with residual mismatch priced by the clock chord; a different compute price would change the sizes, not the registered signs at `s_k` and `2 s_k`.
