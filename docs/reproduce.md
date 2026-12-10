# Reproducing

There are four levels. The first three run on a laptop CPU with no GPU; the fourth is the original compute.

## Level 1. Tests and tables (seconds)

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e ".[test]"
pytest                                   # 52 pass, 4 skipped without a checkpoint
python scripts/reproduce_tables.py       # the headline numbers recomputed from data/
python scripts/reproduce_tables.py --boot 100000    # the registered bootstrap size
```

`reproduce_tables.py` recomputes, from the released tables only:

* the cross-family sign test (16 of 16, p = 3.05e-05; 15 of 15 without hopper ck2), the TD-MPC2 REML pooling in d_z (+0.272 [+0.003, +0.541]) and in % of the budget (+17.13 [-4.90, +39.16]);
* every one of the 37 cell points from its per-id paired differences (worst relative miss 1.5e-10; the registered guard allows 1e-9);
* the hopper-hop ck2 contrasts of E139-R and E145 from the per-episode returns and plan counts of the registered arms (n = 800 each), for example `T(own) - T(PF-32) = -87.50 [-94.55, -80.56]` against the registered `-87.50 [-94.58, -80.62]`,
  `T(CUSUM) - T(PF-32) = -95.24`, `T(MW) - T(PF-32) = +20.52`, `T(own) - T(MW) = -108.02`, and the information splits `dI`, `dJ`; the ck1 contrast `-8.93 [-12.47, -5.39]`.

Points are exact; intervals are a fresh bootstrap (20,000 draws, seed 7), so they agree with the registered ones (100,000 draws, the registered seeds) to about 0.1-0.5 points.

## Level 2. Against the stored logs (needs the released TD-MPC2 checkpoint; CPU, seconds)

The released **TD-MPC2 5M hopper-hop checkpoint 2** (`hopper-hop-2.pt`, from https://github.com/nicklashansen/tdmpc2; its sha256 in the research log is `b7f0afe7...`) is not redistributed here.

```bash
export BPWA_TDMPC2_CKPT=/path/to/hopper-hop-2.pt
pytest tests/test_stored_records.py -v
```

These tests encode the observations of three stored episodes (the first three of the E145 Stage-0 log, 500 ticks each), recompute own's surprise, PF-32 and `||M e||` with the clean implementation, and compare with the values the experiment code logged at every tick. Measured on 3 Dec 2026
(torch 2.14.0 / numpy 2.5.2; the tests also pass under torch 2.7.1 / numpy 1.24.4): the largest absolute difference over 499 ticks is 1.2e-5 for own, 2.2e-6 for PF-32 and 6.9e-6 for `||M e||`, against the registered plumbing rule (p99 < 1e-4 and max < 1e-3). The CUSUM recomputed from the logged
surprise and the plan ticks equals the logged CUSUM within the rounding of the log (this test needs no checkpoint).

## Level 3. Refit the persistence matrices from a signal-free collection (CPU, about a minute)

```bash
python scripts/fit_from_collection.py --ckpt hopper-hop-2.pt --collect collection.jsonl --train 56000 56150 --out out/
```

The collection format is the one of the fixture (`ep, obs, act, plan_t` per episode, K3 clock). The registered collection is E123's 200 episodes (56000-56199, TD-MPC2 hopper-hop ck2, push-free) and is part of the private research record, not of this repository. Run on it
(a check made on 3 Dec 2026 by the release author, in the registered fit environment torch 2.14.0 / numpy 2.5.3), the clean fit gives **49,800 pairs** (as registered), the registered singular values (`S[0:6] = 13.0176, 6.9541, 4.7723, 4.1506, 3.8346, 3.6247`, `S[31] = 1.7155 > S[32] = 1.6552`),
`M` to a relative Frobenius difference of 8.2e-5 from `data/matrices/pf_M.npy` (max entry 3.0e-5), and a top-32 subspace with minimum principal cosine 0.9999999842 against `pf32_V.npy` (columns agree up to sign to 1.8e-5). It is **not bit-identical**: the registered `M` came from a batched, differently ordered float32 reconstruction, and in this run torch's SVD
raised and the documented numpy fallback was used (this is the situation the fallback exists for). `PF` depends on the subspace only, so signals computed with the refit agree with the registered ones to about 1e-5.

## Level 4. The closed-loop experiments (original compute)

What does not fit on a laptop: the 5M-parameter TD-MPC2 hopper-hop / walker-run / cheetah-run closed-loop evaluations (hundreds of episodes of 500 ticks per arm, 3-iteration MPPI plans on an A100), PlaNet (pixels, CEM) and the JEPA-WM and LeWM planners. The recipe to repeat them with the released code is:

1. **Collect signal-free logs.** Run the planner with `executor.run_episode(..., clock=3)` and store `obs`, `act`, `plan_t` (the fixture is three such episodes).
2. **Fit** `M` and `V` once (`scripts/fit_from_collection.py`, or `fit.fit_persistence`) on a train split of those episodes. Freeze them (record sha256).
3. **Tune each alarm** to the comparison arm's plan count on a tuning block (`tuning.candidate_thresholds`, step A, `tuning.match`); never on the evaluation block.
4. **Evaluate** all arms on a fresh block of episodes with `executor.run_episode(env, planner, ep, alarm=..., theta=...)`; replay each arm's swap partner's plan ticks with `shuffle.shuf_gaps` and `run_episode(..., gaps=...)` for the SHUF arms.
5. **Analyse once**: `stats.pair_bootstrap` on the per-episode `return` and `nplan` vectors of the arms (pairs `(2k, 2k+1)` adjacent), priced at the cell's clock chord `s_k` (`stats.contrast`, `shuffle.split`).

The adapters in `bpwa/adapters/` state how each family's encoder and one-step dynamics plug into the `Planner` interface; the third-party models are used from their upstream repositories (TD-MPC2 https://github.com/nicklashansen/tdmpc2, PlaNet https://github.com/Kaixhin/PlaNet, JEPA-WM https://github.com/facebookresearch/jepa-wms, LeWM https://github.com/lucas-maes/le-wm).
For reference, the registered experiments used: TD-MPC2 5M state-based checkpoints, 3 MPPI iterations per cached plan (a 6-tick cache), 500-tick episodes, 178 mean plans per episode for the matched arms; PlaNet 1.2 on walker-walk with a 4-tick budget; one A100 per job. Costs recorded in the registry include 5.4 GPU-h (E139-R) and 91.8 GPU-h (E141).

## Environments

| Level | Environment used for the checks in this release |
|---|---|
| 1, 2 | Python 3.13 / torch 2.14.0 / numpy 2.5.2 / scipy 1.18; and Python 3.11 / torch 2.7.1 / numpy 1.24.4 / scipy 1.15 (all tests pass in both) |
| 3 | Python 3.12 / torch 2.14.0 / numpy 2.5.3 (the registered fit environment) |

Threads were limited to 2 and the processes niced; nothing needs a GPU.

## What is not claimed

* This repository does not re-run the registered closed-loop experiments, so every closed-loop number in `docs/results.md` is a *registered record*, checked here only by recomputing statistics from the released per-episode tables.
* The clean implementation was validated against stored logs for TD-MPC2 hopper-hop ck2 (the signals) and against registered numbers (the statistics, the tuning interpolation); the other families' adapters are contracts, not executed code.
