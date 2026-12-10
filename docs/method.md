# Method

This page defines every object the paper compares, in the order a reader meets them. Code pointers are to `src/bpwa/`; each function there names the
frozen experiment file it was extracted from.

## 1. The planner and the cached-plan executor

A **world-model planner** has an encoder `z_t = enc(o_t)` and a one-step latent dynamics `z' = f(z, a)`. To act it runs a sampling optimiser (MPPI in
TD-MPC2, CEM in PlaNet, JEPA-WM and LeWM) over imagined rollouts of `f` and returns a plan: a sequence of actions and, with them, the latents the
model *expects* along them.

The **cached-plan executor** (`executor.run_episode`) plans once and then executes the cached actions open-loop. In the experiments the cache holds
`HC = 6` actions, so a plan can be used for at most six ticks. At every tick `t`, with plan age `a = t - tau` since the last plan at `tau`:

```
z_t     = enc(o_t)
signal  = alarm.read(z_t, a)                    # None at a = 0 or past the cache
fire    = a > 0  and  signal > theta
replan  = no cache yet  or  a >= cap  or  a >= len(cache)  or  fire
```

with `cap = HC` for an alarm, `cap = k` for a fixed-cadence **clock** (`K3` replans every 3 ticks), and `cap = gaps[(nplan-1) mod len(gaps)]` for a replayed schedule
(the SHUF arm, section 5). If `replan`, the planner is called and the alarm's *new* references are set **after** the decision, so a signal always reads the
plan being replaced. The loop is the body of `experiments/tdmpc2/e103_run.py::run_ep` (itself `e99_run.run_ep`), with the TD-MPC2 specifics moved behind three
small interfaces (`Env`, `Planner`, `Alarm`).

**Compute accounting.** The executor's cost is the number of plans per episode (each plan costs the same MPPI / CEM call). Planning a third as often is the clock
`K3` (167 plans in 500 ticks). Alarms are always compared at a **matched number of plans** (178 mean plans per episode in the TD-MPC2 experiments), so a better alarm
spends the same planning budget better rather than spending more.

## 2. The alarms

Notation: the plan was made at `tau` from the plan-time latent `z_tau` and cached actions `a_tau, a_{tau+1}, ...`. The planner's own open-loop prediction at age `m` is
`zhat_own(t | tau)`, obtained by rolling `f` forward from `z_tau` along the cached actions (`signals.rollout_open_loop`). The open-loop **error vector** is

```
e_t = z_t - zhat_own(t | tau)
```

| Alarm | Formula | Code | What it reads |
|---|---|---|---|
| **own** | `sig_dev = ||z_t - zhat_own(t | tau)|| = ||e_t||` | `signals.own` | the planner's own surprise (event-triggered MPC's deviation) |
| **accurate predictor's** (the rival, "ft") | `||z_t - zhat_ft(t | tau)||` | `signals.own` on the rival's error | surprise measured by a more accurate predictor of the SAME latents (a fine-tuned copy of the dynamics; a multi-step fine-tuned RSSM; a fine-tuned JEPA predictor) |
| **k-blend** | `||(1-k) e_own + k e_ft||`, i.e. `zhat = zhat_own + k (zhat_ft - zhat_own)` | `signals.blend`, `blend_predictions` | the **k-axis**: `k = 0` own, `k = 1` the accurate rival, `k > 1` beyond it, `k < 0` away from it |
| **mirror** | `||2 e_own - e_ft||` (`k = -1`) | `signals.mirror` | the rival's displacement of own, reversed: LESS accurate than own, yet a better alarm on hopper ck2 |
| **PF-32** | `||V^T e_t||`, `V in R^{512 x 32}` | `signals.pf` | own's error read only in the 32 persistence directions |
| **MW** | `||M e_t||`, `M in R^{512 x 512}` | `signals.mw` | own's error weighted by its **persistence map** (full form; no `m` to choose) |
| **CUSUM** | `g_t = max(0, g_{t-1} + ||e_t|| - kappa)`, `g = 0` at every replan, `kappa` = the median own surprise on signal-free logs (0.37665) | `signals.cusum_step`, `executor.CusumAlarm` | the classical accumulated surprise of event-triggered MPC |

`PF-32` is the 32-direction truncation of `MW`. Write the SVD `M = sum_i s_i u_i v_i^T`; then `||M e||^2 = sum_i s_i^2 (v_i^T e)^2` and `||V^T e||^2 = sum_{i<=32} (v_i^T e)^2`,
so PF reads the same 32 persistent directions with every weight set to 1, and `||V^T e|| <= ||M e|| / s_32` (`s_32 = 1.7155` on hopper ck2). Both are *quadratic event triggers* in the classical family
(`e^T Q e` with `Q = V V^T` or `M^T M`) with `Q` **estimated from signal-free logs of the planner itself**; the registry credits that classical family and claims only the learned
estimation of `Q`, not quadratic triggering.

### Fitting M and V (once, on signal-free logs)

1. Run the planner with no alarm (a fixed clock, K3) and log observations and executed actions.
2. Encode them and compute `e_t` at plan ages 1-3 along each plan (`signals.rollout_errors`).
3. Pair consecutive errors on the same plan, `e_t -> e_{t+1}` with `e_t` at age 1 or 2 (`fit.persistence_pairs`).
4. Ridge: `M = (X^T X + lam I)^-1 X^T Y` transposed, `lam = 1e-3 x mean ||e||^2`, float64 (`fit.ridge_map`).
5. `V` = the top-32 right singular vectors of `M`, `m = 32` fixed and never re-chosen (`fit.top_right_singular`).

The TD-MPC2 hopper-hop checkpoint-2 matrices are in `data/matrices/` with their sha256. On checkpoint 1 torch's CPU SVD does not converge on `M` (27 repeated,
exactly-zero singular values); the registered fallback decomposes the same `M` with `numpy.linalg.svd` and checks that the top-32 subspace equals that of an
independent eigendecomposition of `M^T M` (minimum principal cosine >= 1 - 1e-10). `PF` depends only on the subspace, so the basis of repeated directions is immaterial.

## 3. Matched-plan tuning (the selection rule)

Each alarm has one threshold `theta`. It is chosen so that the alarm makes the same mean number of plans as the comparison arm (`tuning.py`):

1. **Step 0:** on a signal-free log, take percentile levels of the alarm's own signal (`0.35 ... 0.80`) as the candidate grid.
2. **Step A:** run the alarm at each candidate on a tuning block of episodes and record the mean plans.
3. **Select:** interpolate the threshold to the target (178 plans) between the two settings that bracket it, linear in `log(theta)`, rounded to 5 decimals with an exact
   str-float round trip (`tuning.interpolate`). If the grid does not bracket the target, **one** repair step (A2) extends the grid in the needed direction; if it still does
   not bracket it, the arm is reported OFF TARGET and is not silently re-tuned.
4. The tuning block never overlaps the evaluation block. The evaluation arms are then compared with plan counts reported, and any residual plan difference is priced.

`tests/test_tuning_shuffle.py` reproduces the registered E145 selections (0.0535664, 0.290672, 0.0540009) from their stored step-A tables.

## 4. Pricing

Plans are not free, so a comparison at *nearly* matched plans is priced: the **priced value** of an episode is

```
T = return - s_k x plans
```

where `s_k` is the cell's **clock chord**: the slope of return against plans between the K3 and K2 clocks (return lost per plan skipped), measured per cell
(hopper ck2: 1.598174; hopper ck1: 0.363412; walker-run about 0.20; E137's price table is in `data/cells_e144.csv`, column `price`). The registered primary contrast is
`T(own) - T(X)` at `s_k` (a second reading at `2 s_k` and an unpriced one are sensitivities). `shuffle.price` and `stats.contrast` compute it; the interval is a
**paired swap-pair bootstrap** (`stats.pair_bootstrap`): the evaluation block is cut into swap pairs `(2k, 2k+1)` and a pair is the resampling unit.

## 5. The information split (SHUF replays)

An alarm's value has two parts: what it *knows* about when the plan is stale (information) and *when* it happens to fire (the rhythm and where its plans fall). A **SHUF replay**
(`shuffle.py`) runs the planner on a fixed schedule equal to the plan ticks of the alarm's swap partner episode (`2k <-> 2k+1`): the same number of plans and the same gap
profile, but timing that carries no information about the episode it is replayed on. With `Y(.)` the mean priced value of an arm and `SHUF_X` the replay of `X`:

```
I_X = Y(X) - Y(SHUF_X)                       information the alarm adds
T6  = Y(own) - Y(X) = dI + dJ               an exact identity (asserted in every bootstrap draw)
dI  = I_own - I_X,   dJ = Y(SHUF_own) - Y(SHUF_X)     (the timing / rhythm part)
```

The mechanism label is read from the intervals by `shuffle.label`: **INFORMATION-DRIVEN** (dI excludes 0 and dI - dJ excludes 0 on the side of dI), **TIMING-DRIVEN**
(the mirror), **BOTH**, **OPPOSED** (dI and dJ significant with opposite signs) or UNRESOLVED. `T6` is the registry's name for the paradox contrast, own against a more accurate rival.

## 6. The staleness-forecast law (SF)

Before a closed-loop test, a **signal-free statistic** predicts which of two alarms will be better (`law.py`). On a log of the planner running with no alarm, at ticks at plan age
1 or 2 whose next tick is on the same plan, record each alarm's squared signal `s_X(t)` and `v(t) = ||e_own(t+1)||^2`, the staleness the plan will have next tick. An alarm that fires on the
top `q = 0.34` of its own signal captures `G(X) = sum of v over the fired ticks / sum of v over all ticks` (per age, strict `>`, linear percentile). The law's statistic is

```
D = G(own) - G(X)        D > 0: the law calls own the better alarm
```

with a 95% episode-bootstrap interval. It is **frozen before each test**: `D` and its interval are computed on stored signal-free logs, written down in the registration, and only then is the
closed-loop experiment run; the prediction is graded by sign and order, never trusted for size (the registry records the size misses). Its assumption is that next-tick error stands in for
the value of replanning; the registered tests have not removed that assumption.

## 7. What enters the controller

*Controller input:* the observation only (its encoder latent, the planner's own predictions, the frozen `V` / `M`). *Training-label input:* none for the alarms (they are fitted on signal-free
observations and actions of the planner itself). *Evaluation:* episode returns, plan counts and rewards. No simulator state or future information enters any decision.
