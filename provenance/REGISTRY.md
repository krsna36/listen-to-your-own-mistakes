# Provenance: claim -> registered experiment

Each claim of the paper maps to the experiment that registered and tested it. `prereg` is the registration file in the private research log (`analysis/`), `registered` the commit that first added it (before any episode of the experiment), and `result` the last commit that touched it (the RESULT section appended after the single analysis). The private research repository is not part of this release; these identifiers let its owners locate the record.

| Claim | Experiment | SPEC | prereg | registered | result |
|---|---|---|---|---|---|
| Planning a third as often keeps about 95% of the return (walker-run, cheetah-run) | E132b | 9.66 | e132b_prereg.md | 4e58623e | 9ad55d4c |
| Own's surprise on a third of the planning time keeps 96-97% / 77% of the published controller's return | E132 | 9.65 | e132_prereg.md | f1f3bcf8 | 929e029b |
| Own's surprise adds 1.1-1.3% (walker, cheetah) / 7.75% (hopper) over a clock at the same planning time | E132b | 9.66 | e132b_prereg.md | 4e58623e | 9ad55d4c |
| A more accurate predictor is a worse alarm: 16 of 16 cells, three families, p = 3.05e-05 | E144 (cells E100, E110, E118, E123, E120, E109, E113, E114, E134, E141) | 9.77 | e144_prereg.md | 8a68cda2 | 8df36bbd |
| T6 on hopper-hop ck2 / ck3 (with margin pooled) | E123 | 9.53 | e123_prereg.md | c40f5260 | edb1a741 |
| T6 on hopper-hop ck1 (a second checkpoint chosen by rule) | E134 | 9.69 | e134_prereg.md | 4e58623e | 82760e0c |
| T6 replicates across fine-tuning seeds on hopper; the advantage is information | E125 | 9.59 | e125_prereg.md | 52cac607 | ca79b94a |
| T6 on walker-run (three checkpoints), the prospective law falsified, own a local optimum | E100, E106, E110, E111 | 9.35, 9.38, 9.39 | e100_prereg.md<br>e106_prereg.md<br>e110_prereg.md<br>e111_prereg.md | 11c108d0<br>288c2fdd<br>b51455b2<br>f98e7c15 | 9d47964f<br>f730b3e3<br>84bfc278<br>2b0e39e5 |
| T6 on cheetah-run (direction only) | E118, E119 | 9.46, 9.52 | e118_prereg.md<br>e119_prereg.md | 31647f17<br>30c61b0b | 8cff4697<br>262237d1 |
| T6 under pushes (walker-run, cheetah-run) | E109, E113, E114 | 9.40, 9.41, 9.43 | e109_prereg.md<br>e113_prereg.md<br>e114_prereg.md | f3192890<br>b05aee99<br>b05aee99 | 10c0ab26<br>7939d994<br>ad0980c8 |
| T6 on PlaNet walker-walk and its replication | E120, E131, E138 | 9.55, 9.70, 9.72 | e120_prereg.md<br>e131_prereg.md<br>e138_prereg.md | 65d712ab<br>de1b6d0a<br>66a98518 | 3b5b871b<br>de536ca6<br>fe32f6f0 |
| T6 on JEPA-WM (through timing; success rate not resolved) | E141 | 9.76, 9.76a | e141_prereg.md | 64991ad1 | fb881f01 |
| LeWM is the boundary (equivalent; no traction) | E127, E142 | 9.56, 9.74 | e127_prereg.md<br>e142_prereg.md | 67848fb9<br>64991ad1 | e2305582<br>83132f58 |
| Own beats an independently trained, partly more accurate model | E133, E129 (stopped) | 9.68, 9.62 | e133_prereg.md<br>e129_prereg.md | 4e58623e<br>ead1c3eb | 21da1dcf<br>13613afa |
| Own beats model-free triggers; ck1 mechanism is both information and timing | E140 | 9.71 | e140_prereg.md | 3018c0cf | 82e64382 |
| The accurate predictor's alarm fires more irregularly (12 of 12, p = 5e-4) | E146 | 9.78 | e146_prereg.md | 4fd14efb | dae41b2a |
| The staleness-forecast law's order held prospectively; sizes not; one abstention | E130, E135, E134 | 9.64, 9.67, 9.69 | e130_prereg.md<br>e135_prereg.md<br>e134_prereg.md | bfba1064<br>4e58623e<br>4e58623e | 9ecd39e0<br>4ce0be40<br>82760e0c |
| The mirror (k = -1) is a better alarm than own on hopper ck2 (a miss of all seven frozen accounts) | E126 | 9.57 | e126_prereg.md | 2c204958 | 82afa404 |
| The regularity law (a trigger's own age tilt) refuted on TD-MPC2, held on PlaNet | E124 | 9.54, 9.63 | e124_prereg.md | 30dd3ab7 | 115b80fa |
| PF-32 beats own's raw surprise (hopper ck2) | E139-R | 9.73 | e139_prereg.md | 3018c0cf | 47cafa90 |
| PF-32 beats CUSUM; ‖M e‖ beats PF-32 and own; PF-32 on ck1 | E145 | 9.79 | e145_prereg.md | de717144 | 51286c5e |
| PF beats own on PlaNet through timing | E143 | 9.75 | e143_prereg.md | a1777bdd | 140fd3d6 |
| ‖M e‖ beats own's raw surprise on two TD-MPC2 tasks (hopper-hop +63.1, walker-run +1.4) and keeps 89.3% / 97.1% of the published controller's return on 36% of its planning | E147 Part T | 9.81 | e147_prereg.md | 6b975400 | cbd21bd5 |
| PlaNet walker-walk: a 4-tick clock beats every cap-12 alarm; ‖M_P e‖ adds nothing to own there | E147 Part P | 9.80, 9.80a | e147_prereg.md | 6b975400 | cbd21bd5 |
| cheetah-run (a labelled follow-up): ‖M e‖ matches own within 1% and keeps 96.6% on 36.3% of the planning; the whitened innovation (NIS) is worse than own (hopper ck2) | E149 | 9.82 | e149_prereg.md | 8f20a4ef | bd2247c7 |
| PlaNet walker-walk: the bounded-gap window only ties the clock once its check is charged; a clock shaped like the window's timing beats the uniform clock; every-tick cheap planning is far worse | E150 | 9.83 | e150_prereg.md | aa9db4fa | 0822bf86 |
| Fitting an independently trained model's dynamics to the planner's transitions made it a worse alarm by mean return (+53.9, though the fitted model fell less often; one cell, hopper-hop ck2) | E151 | 9.84 | e151_prereg.md | aa9db4fa | 887b221a |
| Under observation noise (sigma = 0.05, walker-run ck2), raw surprise breaks (-58.3 vs clock) and CUSUM fails (-54.5); noisy-fitted ‖M e‖ discounts sensor noise (R_MECH = 0.394 < 0.5) and recovers 83% of the collapse (+48.4 vs raw, +45.5 DiD, +44.6 vs CUSUM) yet stays -9.9 below a clock and -112.1 below every-tick cheap planning (LITE2); hopper-hop hit its registered Stage-2 fallback STOP | E148 | 9.85 | e148_prereg.md | fb8fda00 | 71448491 |
| ‖M e‖_2 beats a faithful AdaReP adaptive-threshold baseline (arXiv:2606.23079) by +105.43 [+98.90, +111.92] at s_k (price-robust at 2 s_k: +100.26; winning config L_only, c_d = 0, c_L = 0.5); AdaReP ties static-threshold own (+2.60 [-4.59, +9.87], NOT RESOLVED; one cell, TD-MPC2 hopper-hop ck2) | E152 | 9.86 | e152_prereg.md | cee371db | 7db1c2fd |
| Reversal on PlaNet cheetah-run (2nd pixel-RSSM task, Mac lane): the more accurate rival beat own (own12 - riv12 = -12.89 [-18.56, -7.21], price-robust), driven by the rival firing more regularly (Var_gap ratio 0.944 < 1, timing dJ = -7.07 [-13.03, -1.15], dI unresolved -5.82); the uniform 4-tick clock K4 beat both alarms (own12 - K4 = -88.60) and held-out rho_M = 0.965 | E153 | 9.87 | e153_prereg.md | c4f461c2 | 593b12eb |
| DINO-WM (ViTPredictor, shared dinov2_vits14 encoder) on MetaWorld mw-reach-wall (n = 600): own decisively beat a 2.75x more accurate same-latent rival on BOTH mean distance (+10.77 mm [+8.93, +12.67], d_z = +0.46) AND binary final success (+7.17 pp [+2.17, +12.17], 47.8% vs 40.7%), driven by timing regularity (dJ = +10.19 mm, Var_gap 1.59x, 1-tick share 31.5% vs 13.1%), and beat the check-charged clock hull by +5.21 mm [+3.65, +6.79] | E155 | 9.88 | e155_prereg.md | 654380c9 | fbc82225 |
| TD-MPC2 Option B suite (n = 800 / 400): Predicted Next-Step Error (PNSE) beat critic Gauss-Newton Q_V on hopper (+27.62 [+21.22, +34.04]) and walker (+2.09 [+1.54, +2.64]), beat AdaReP d_only (+3.84) and per-age NIS_AGE (+12.32) on walker, improved over own under OOD 50 N physical pushes using push-free M (+6.93 [+4.10, +9.79]), and delivered 2.70x real GPU wall-clock speedup (6,907 vs 18,673 ms/ep); debouncing g_min = 2 widened own > ft (+83.01 / +97.11, 2x2 -18.40) and budget sweep held at 125 (+36.91, Var_gap 0.997) & 250 (+148.59); nisage_h & cnom_h registered NOT READ | E157 | 9.89 | e157_prereg.md | abe970b4 | 3620aa23 |
| DINO-WM MetaWorld mw-reach-wall follow-up (n = 600): own beat debounced accurate rival FT_DEB (g_min = 2, rival only) by +7.24 mm [+5.79, +8.76] (success 47.8% vs 46.5% NR, Var_gap 0.79x); PNSE was equivalent to own within +-4.0 mm (-1.12 mm [-2.41, +0.13], offline rho_M = 0.978; +-2.0 mm NR); per-age Ledoit-Wolf NIS_m doubled gap variance (2.15x; own - NIS_m INDETERMINATE at |dFPE| = 0.556, raw +10.42 mm & -12.8 pp); FT_AGE registered NOT READ | E156 | 9.90 | e156_prereg.md | abe970b4 | 2aa9db6b |
| Confirmatory TD-MPC2 4-task + mechanistic + System-1/2 (pi_0-between) suite (13,600 fresh paired episodes, 23/23 ON TARGET, 23/23 plumb r = 1.000000 / 0 flips across 220,759 ticks, Brier 0.1113): on hopper-hop (n = 400), PNSE_15 beat lag-0 PCA Q = Sigma (+66.75 [+55.35, +79.27], cos_F = 0.018), zero-fit EMA (+123.18), K3it3 (+156.92), and compute-charged per-tick online critic backprop (+9.75 [+1.60, +17.87] at s, +63.30 at 2s; unpriced critic +43.80); on hopper-hop-backwards (n = 400, rho_M = 0.648), PNSE_15 beat raw (+13.17) and Q = Sigma (+15.19), while PNSE+pi_0 (934.9, 0.7% falls) beat K3+pi_0 (+94.15) and matched every-step PUB (931.9, +1.49 [-3.70, +6.49]) on 1/3 plans (tying own+pi_0 936.2); on walker-run-backwards (n = 400, gap cliff), PNSE_15 beat raw (+19.78) while K3 beat H_max=6 triggers (+255.44); on 21-DoF humanoid-walk (n = 100, Lyapunov floor), PUB (910.8, 0% falls) dwarfed K2 (279.3), LITE2 (202.8), K3 (73.1), and alarms (44-52) | E158 | 9.91 | e158_prereg.md | dc800042 | 0f90d6d8 |
| Confirmatory cross-architecture pixel PlaNet cartpole-swingup (64x64 pixels, 230-d stochastic RSSM, cold-start CEM, zero critic, n = 200 paired, Mac MPS): offline rho_M = 0.919, cos_F(M^T M, Sigma) = 0.006; at cap=6, PNSE beat raw self-error by +107.70 [+85.4, +129.7] and lag-0 PCA Q = Sigma by +74.44 [+51.1, +97.4] (both price-robust at 2s; +70.33 vs Q = Sigma at cap=12), while fixed 4-step K4 beat alarms (+128.80) | E159 | 9.92 | e158_prereg.md | dc800042 | d6f8bba1 |
| Stops and non-results: PlaNet cartpole OFF TARGET; JEPA-WM information term unresolved | E128, E127 | 9.60, 9.61 | e128_prereg.md<br>e127_prereg.md | d062160a<br>67848fb9 | 9305dcac<br>e2305582 |

## Code provenance (frozen experiment file -> release function)

| Release | Frozen source in the private research repository |
|---|---|
| `bpwa.executor.run_episode` | `experiments/tdmpc2/e103_run.py::run_ep` (= `e99_run.run_ep`; `e145_run.run_ep` is a byte-exact copy of the same body) |
| `bpwa.signals` (own, blend, mirror) | `e99_run.py` / `e106_run.py` (blend rung), `e130_prefreeze.py::sf_signal` |
| `bpwa.signals` (pf, mw, error vector, reroll) | `e145_run.py::signals103 / vec_of / reroll` |
| `bpwa.signals.cusum_*` | `e103_select.py::cusum_step`, `e145_run.py::signals103`, `e145_select.py` (CUSUM-PLUMB) |
| `bpwa.signals.rollout_errors`, `plan_ages` | `analysis/e139_review_work/lat.py::rollout_errors / ages` |
| `bpwa.fit` (pairs, ridge, V by SVD) | `analysis/e139_review_work/p5_subspace.py::pairs`, `p8_pf_freeze.py::fitV` |
| `bpwa.fit.top_right_singular` (documented fallback) | `experiments/tdmpc2/e145_fitc.py::fallback_svd / fit_route` |
| `bpwa.tuning` | `e90_select.py::interpolate`, `e91_select.py::pct`, `e103_select.py::match_one / interp` |
| `bpwa.shuffle` | `e121_select.py::partner / shuf_tuple / replay_ticks`, `e93_select.py::check_schedule`, `e130_analyse.py::derive / dec_mirror`, `e145_shuf.py` |
| `bpwa.stats` (bootstrap, summ) | `e130_analyse.py::boot`, `e123_analyse.py::summ / q2` |
| `bpwa.stats` (sign test, REML, HKSJ, d_z) | `e137_synthesis.py` (frozen, md5 a69bb585...; imported unchanged by `e144_synthesis.py`) |
| `bpwa.stats.equivalent` | `e129_analyse.py::equivalent` |
| `bpwa.law` | `e130_prefreeze.py::sf_episodes / sf_signal / sf_prep / sf_G`, `analysis/e139_review_work/p8_pf_freeze.py::boot` |
| `bpwa.adapters.tdmpc2.load_latent_model` | `analysis/e139_review_work/lat.py::build` |

## Data provenance

| File | Source |
|---|---|
| `data/cells_e144.csv`, `data/per_id_e144.csv.gz` | `results/e144/e144main/report.json` (cells) and E144's own per-id loaders (the points were re-checked against the registered points to 1e-9 relative by E144's hard guard) |
| `data/e145_arms.csv` | per-episode `ret` and `nplan` of the E130 (own, SHUF_own), E139-R (PF-32, SHUF_PF-32), E145 (CUSUM, PNSE, PF-C and their SHUF), and E134 (ck1 own and SHUF_own) evaluation blocks |
| `data/matrices/` | frozen float64 persistence operators `pf32_V.npy`, `pf_M.npy`, `pf32_V_c1.npy` (SHA-256 verified in `SHA256SUMS`) |
| `data/fixtures/e145_log0_r_3ep.jsonl` | first three episodes of the E145 hopper-hop checkpoint 2 offline fixed-clock collection (observations, actions, plan ticks, and logged signals) |
