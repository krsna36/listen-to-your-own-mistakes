# Registered results

Every result the paper uses, from the private research registry (`SPEC` entries 9.35-9.79; the entry number is given in each heading). For each: the **point and 95% interval**, the **cell**
(task, checkpoint, family, conditions), the **experiment** that registered and ran it, its **registered reading**, and what the registry **may** and **may not** say. Failed and missed predictions
are included; the project hides none. Intervals are 95% percentile bootstrap intervals over swap pairs unless stated. All contrasts are priced at a matched number of plans
(`T = return - s_k x plans`, see `method.md`) and oriented so that **positive = the first-named arm is better**, unless a sentence says otherwise.

Tables R1-R3 are generated from `data/cells_e144.csv` (E144's re-run of E137's registered synthesis); the point of every cell is reproduced from its per-id records
(`data/per_id_e144.csv.gz`, `scripts/reproduce_tables.py`). Experiment ids refer to `docs/experiments.md`; the claim-to-registration map is `provenance/REGISTRY.md`.

**Vocabulary.** *own* = the planner's own surprise; *ft*, *rival* = a more accurate predictor of the same latents (a fine-tuned copy of the dynamics; on PlaNet a multi-step fine-tuned RSSM; on JEPA-WM a fine-tuned predictor);
*T6* = own minus the rival at matched plans; *mirror* = the k = -1 blend; *PF-32* = `||V^T e||`; *MW* = `||M e||`; *dI*, *dJ* = the information and timing parts of a contrast (`T6 = dI + dJ`).
*HELD / REFUTED / NOT RESOLVED / DIRECTION ONLY / WITH MARGIN* are the registered readings: with margin means the interval's bound clears a pre-registered margin; direction only means the interval excludes 0 but not the margin.

## A. Planning a third as often, and what the planner's own surprise adds

**9.65, E132 (hopper-hop, walker-run, cheetah-run; TD-MPC2 5M; A100).** Own's surprise trigger at about 178 plans against the published controller (every tick, 6 iterations): **96.9% of its return on 36.8% of its planning time (walker-run), 96.3% on 35.8% (cheetah-run), 76.7% on 35.4% (hopper-hop; 73% and 82% by checkpoint)**.
Every frozen range was IN. The published controller is 1-3% better than the trigger's planner run at every tick. Registered cost 19.57 GPU-h. *Not* licensed: that triggering is what keeps 96-97%.

**9.66, E132b.** The anchor is mostly **thinning**. A signal-free clock at the trigger's planning time keeps **95.7% (walker-run), 95.2% (cheetah-run) and 68.9-69.8% (hopper-hop)** of the published controller's return.
What triggering adds (PRIMARY HELD, LB > 0 on walker-run and cheetah-run): own minus the clock chord at own's planning time

| Task | own - clock chord | 95% | share of the published controller's return |
|---|---|---|---|
| walker-run | +11.43 | [+8.19, +14.95] | 1.29% |
| cheetah-run | +10.25 | [+1.92, +18.61] | 1.12% |
| hopper-hop | +41.33 (ck2 +78.7, ck3 +3.9, not resolved) | [+31.48, +51.23] | 7.75% |

Against the best signal-free arm (G*) on hopper: +36.41 [+25.32, +45.29]. All 27 frozen predictions landed IN. **May say:** "a signal-free clock at the same planning time keeps about 95% of the published controller's return; replanning
on the planner's own surprise adds about 1.1-1.3% of that return on walker-run and cheetah-run and about 7% on hopper-hop". **May not say:** that triggering is what keeps 96-97%. The runtime bench was not measured (a crash; descriptive).

## B. The paradox: a more accurate predictor is a worse alarm

The comparison: the same planner, the same number of plans; the alarm reads either the planner's own error `e_own` or the error `e_ft` of a more accurate predictor of the same latents. T6 > 0 means own's alarm is better.

E144 (9.77, with E137's registered re-run): **own's error is the better alarm in its point estimate in 16 of 16 cells** (push-free 10 of 10, pushed 6 of 6) across TD-MPC2, PlaNet and JEPA-WM; exact two-sided sign test **p = 3.05e-05**;
hopper ck2 excluded **15 of 15** (p = 6.10e-05). Both cells against *other* rivals are also positive (E133; LeWM's L6-T3, whose own reading is EQUIVALENT). TD-MPC2-only REML pooled in d_z (k = 8, E137's primary stratum with E134's ck1):
**+0.272 [+0.003, +0.541]** (HKSJ), prediction interval [-0.56, +1.10], I^2 0.997. The same pooled in % of the planning budget is **+17.13 [-4.90, +39.16]** (HKSJ; tau^2 685, prediction interval [-50.9, +85.1]); the registry moved that unit to the appendix because
it is unstable where a cell's clock slope is flat (hopper ck1 reads +80.8%). Per-family median d_z: TD-MPC2 +0.13, PlaNet +0.21, JEPA-WM +0.35, LeWM +0.04.
**May not say:** "T6 holds in all four families" (several cells are positive but unresolved; LeWM is EQUIVALENT). The sign test is descriptive: it adds no registry licence beyond its cells.

E144's descriptive prediction that the information term's d_z (I_own / its paired SD) and T6's d_z are positively rank-correlated across the cells that measured it (k = 4) read rho +0.600, with a bootstrap 95% interval over cells of [-1.000, +1.000]: positive in sign, uninformative in size. E144 is a descriptive synthesis; the paper's statement is the sign test and the standardised effect, with the cell table below.

### Table R1. The 16 cells of the cross-family sign test (E144)

Unit: priced return points at the cell's clock chord (TD-MPC2, PlaNet); metres of final distance to the target for JEPA-WM (positive = own is the better alarm).

| Exp | Cell | Family | own - rival, point [95%] | n | d_z | % of budget |
|---|---|---|---|---|---|---|
| E100 | walker-run ck2 | TD-MPC2 | +1.116 [-0.019, +2.273] | 400 | +0.095 | +3.14% |
| E100 | walker-run ck3 | TD-MPC2 | +3.711 [+2.816, +4.684] | 400 | +0.391 | +10.07% |
| E110 | walker-run ck1 | TD-MPC2 | +1.417 [+0.810, +2.062] | 800 | +0.157 | +3.94% |
| E118 | cheetah-run ck2 | TD-MPC2 | +4.231 [-0.147, +8.618] | 3200 | +0.033 | +6.40% |
| E118 | cheetah-run ck3 | TD-MPC2 | +2.686 [-1.612, +6.973] | 3200 | +0.022 | +8.22% |
| E123 | hopper-hop ck2 | TD-MPC2 | +58.693 [+54.943, +62.438] | 3200 | +0.548 | +20.63% |
| E123 | hopper-hop ck3 | TD-MPC2 | +2.846 [-1.314, +6.954] | 3200 | +0.024 | +3.72% |
| E120 | PlaNet walker-walk | PlaNet | +39.224 [+30.935, +47.651] | 2000 | +0.209 | +11.97% |
| E109 | walker-run ck2 50 N | TD-MPC2 | +1.689 [-0.791, +4.160] | 1000 | +0.042 | +1.29% |
| E109 | walker-run ck3 50 N | TD-MPC2 | +6.439 [+4.495, +8.403] | 1000 | +0.204 | +7.32% |
| E113 | walker-run ck2 25 N | TD-MPC2 | +2.205 [+0.848, +3.577] | 600 | +0.129 | +4.36% |
| E113 | walker-run ck3 25 N | TD-MPC2 | +3.459 [+2.509, +4.425] | 600 | +0.289 | +10.21% |
| E114 | cheetah-run ck2 125 N | TD-MPC2 | +11.930 [+7.067, +16.861] | 3200 | +0.085 | +18.05% |
| E114 | cheetah-run ck3 125 N | TD-MPC2 | +10.175 [+5.388, +14.938] | 3200 | +0.074 | +31.15% |
| E134 | hopper-hop ck1 | TD-MPC2 | +52.257 [+48.411, +56.120] | 800 | +0.910 | +80.78% |
| E141 | JEPA-WM reach-wall | JEPA-WM | +0.00765 [+0.00644, +0.00891] | 1200 | +0.353 |  |

### Table R2. Replications and other rivals of the same registry (E144 / E137 cells that are not in the 16-cell test)

| Exp | Cell | Family | own - rival, point [95%] | n | d_z | % of budget |
|---|---|---|---|---|---|---|
| E106 | walker-run ck2 | TD-MPC2 | +0.834 [-0.226, +1.913] | 400 | +0.076 | +2.35% |
| E106 | walker-run ck3 | TD-MPC2 | +4.347 [+3.490, +5.255] | 400 | +0.482 | +11.80% |
| E111 | walker-run ck2 | TD-MPC2 | +0.691 [-0.270, +1.606] | 400 | +0.072 | +1.95% |
| E111 | walker-run ck3 | TD-MPC2 | +3.594 [+2.784, +4.393] | 400 | +0.438 | +9.75% |
| E119 | cheetah-run ck2 | TD-MPC2 | +4.816 [+0.935, +8.643] | 3200 | +0.043 | +7.29% |
| E119 | cheetah-run ck3 | TD-MPC2 | +2.545 [-1.240, +6.246] | 3200 | +0.023 | +7.79% |
| E125 | hopper-hop ck2 | TD-MPC2 | +65.267 [+59.116, +71.367] | 800 | +0.738 | +22.94% |
| E125 | hopper-hop ck3 | TD-MPC2 | +1.581 [-5.863, +8.945] | 800 | +0.014 | +2.07% |
| E126h | hopper-hop ck2 | TD-MPC2 | +60.057 [+53.217, +66.909] | 800 | +0.602 | +21.11% |
| E130 | hopper-hop ck2 | TD-MPC2 | +57.275 [+49.969, +64.596] | 800 | +0.549 | +20.13% |
| E133 | hopper-hop ck2 (X_ft) | TD-MPC2 | +86.414 [+79.403, +93.476] | 800 | +0.848 | +30.38% |
| E131 | PlaNet walker-walk | PlaNet | +34.022 [+28.267, +39.676] | 4000 | +0.185 | +10.39% |
| E142 | LeWM reacher (pushes) | LeWM | +0.00367 [-0.00034, +0.00768] | 2000 | +0.039 |  |
| E138 | PlaNet walker-walk | PlaNet | +27.546 [+14.610, +40.422] | 800 | +0.148 | +8.41% |

### Table R3. Model-free triggers (E140) and the information term I_own = own - SHUF_own (descriptive in E144)

| Exp | Cell | Family | own - rival, point [95%] | n | d_z | % of budget |
|---|---|---|---|---|---|---|
| E140 | hopper-hop ck2: own - mf_persist | TD-MPC2 | +41.510 [+35.152, +47.693] | 800 | +0.465 | +14.59% |
| E140 | hopper-hop ck2: own - mf_cvp | TD-MPC2 | +59.753 [+53.473, +65.818] | 800 | +0.678 | +21.00% |
| E140 | hopper-hop ck2: own - lin | TD-MPC2 | +69.322 [+62.718, +75.772] | 800 | +0.744 | +24.37% |
| E123 | I_own hopper-hop ck2 | TD-MPC2 | +117.098 [+113.002, +121.190] | 1600 | +1.465 |  |
| E123 | I_own hopper-hop ck3 | TD-MPC2 | +27.419 [+22.407, +32.414] | 1600 | +0.280 |  |
| E134 | I_own hopper-hop ck1 | TD-MPC2 | +46.661 [+41.688, +51.598] | 800 | +0.732 |  |
| E141 | I_own JEPA-WM reach-wall | JEPA-WM | +0.00112 [-0.00007, +0.00232] | 1200 | +0.051 |  |


The unit of E142's cell is radians of final reaching error, oriented so that positive = own better (the registered reading is own e1 - e3 = -0.0037 rad [-0.0077, +0.0003], EQUIVALENT at the margin 0.015).

### The individual experiments

**TD-MPC2, walker-run (9.35, 9.38, 9.39; E106, E110, E111, and E100's H-D1).**
- E100 H-D1 (first registered, ck2 / ck3): own - ft_hi +2.413 [+1.690, +3.164] pooled, UNRESOLVED against the margin; per checkpoint +1.116 [-0.019, +2.273] / +3.711 [+2.816, +4.684].
- E106 (9.35): own - ft_hi replicates fresh at +2.59 [+1.91, +3.29], BETTER with margin. **The prospective two-factor law was FALSIFIED** (H-LAW' NOT HELD; slope -0.53 [-0.83, -0.21] of observations on its frozen predictions; it expected the mirrors to beat own on walker-run and they lost). New measured fact on walker-run: own is a local optimum among monitors along every tested ray; the loss is near-quadratic (S-EVEN +6.9 [+4.7, +9.1]).
- E111 (9.38): the value follows the PLANNING model on ck2 too (S-SWAP2 +1.52 [+1.31, +1.73]); on ck3 the original dynamics keep +1.36, which qualifies the claim there; T6 is robust to the fine-tuning data order (3 of 3 seeds positive).
- E110 (9.39): a third walker-run checkpoint: own - ft_hi +1.42 [+0.81, +2.06] (R-D1-1 HELD); positive on 3 of 3 checkpoints (I^2 0.89). The equal-accuracy dissociation was NOT READ on ck1 (MC-match failed). No prospective share law is established.

**TD-MPC2, cheetah-run (9.46, 9.52; E118, E119).** Without pushes: own - ft_hi +3.46 [+0.42, +6.52] (pooled E118; DIRECTION ONLY); the neither-flip contrast is +2.70 [+1.82, +3.59] (NOT ONLY FLIPS). E119 reuses E118's own arm; own beats two more data-order runs of the fine-tuning recipe by +3.68 [+1.00, +6.34]; the licence "not specific to one fine-tuned copy" is GIVEN, but E119 does not independently replicate the cheetah direction. A two-task statement (walker-run with margin / direction only, cheetah-run direction only) carries the weaker grade.

**Under pushes (9.40, 9.41, 9.43; E109, E113, E114).** At 50 N Poisson torso pushes on walker-run, own - ft_hi +4.06 [+2.49, +5.64], BETTER (H-ND1 HELD); under 25 N +2.83 [+2.01, +3.66]; the own - truth gap *grows* with force (E113: g(50) - g(25) = +14.66 [+9.04, +20.31], H-DR-T HELD, wording "compatible with certainty equivalence", never "a law"). The prospective quantitative law (PRED-DR) was NOT READ (the 75 N STOP). On cheetah-run with 125 N pushes: own - ft_hi +11.05 [+7.60, +14.51] (E114, with margin; "with pushes applied", one fine-tuned copy, about 72% of the mean from flip seeds). Pushes are exogenous torso pushes; the advantage is spread over ticks, not only after a push.

**TD-MPC2, hopper-hop (9.53, 9.57, 9.59, 9.64, 9.69; E123, E125, E126, E130, E134).**
- E123 (9.53): own beats ft_hi **WITH MARGIN**, pooled over checkpoints 2-3: +30.77 [+27.98, +33.54] (ck2 +58.69 [+54.94, +62.44]; ck3 +2.85 [-1.31, +6.95]); ft_hi is 28-32% more accurate. A prospective *dose* prediction HELD in ordering: own's advantage tracks the information its timing carries (I_own +117.1 on ck2, +27.4 on ck3; ck2 - ck3 contrast +55.85 [+50.24, +61.45]). **T1's magnitude band failed (about 5x too small).** The FALL qualifier is unavailable for this cell.
- E125 (9.59): across three fine-tuning seeds, own - mean(ft_s2, ft_s3) +33.42 [+28.66, +38.22], WITH MARGIN. On ck2, T +65.27 = dI +62.91 + dJ +2.36: INFORMATION-DRIVEN. SC-7 / SC-7b HELD; all 11 SC rows held (Brier 0.015).
- E126 (9.57): **the mirror (k = -1) is the better trigger on hopper ck2: own - mirror -32.13 [-39.02, -25.07]** (the mirror is 1.55x LESS accurate than own); own - ft_hi +60.06 [+53.22, +66.91] replicated; the registered decisive reading FAILED (rho -0.535, outside all seven frozen accounts' predictive intervals). "The planner's own model is the best alarm" is RETRACTED as a general claim; own beats ensemble-disagreement (+53.76 [+46.70, +60.99]) and value drop (+170.42) on hopper (Part R).
- E134 (9.69): hopper-hop ck1, an unseen checkpoint chosen by rule: own - ft_hi_ck1 +52.26 [+48.41, +56.12] (at 2 s_k +51.26 [+46.53, +55.97]). The in-chain registration was valid, but the staleness-forecast calls ABSTAINED (their intervals included 0), so ck1 adds nothing to SF's prospective record; DOSE-ck1 held in ordering only (the linear dose law fitted to ck2 / ck3 predicts +14.8).
- E133 (9.68): own's surprise beats an independently trained TD-MPC2 model (fine-tuned in its own latent; equal at age 1, 41-63% more accurate in latent at ages 2-3) by **+86.4 [+79.4, +93.5]**; INFORMATION (dI +84.6 [+75.7, +93.4], timing +1.8, not resolved). Scope: one cell, one independent model, partly more accurate; it is not "more accurate at every horizon". E129 (9.62) had STOPPED earlier (MC-ACC-X: relE ratios [0.995, 0.591, 0.369] not below 0.95 at age 1); there own - X_raw (the released independent model, 5.1x LESS accurate) was +19.2 [+6.3, +31.4], accuracy's prediction holding and the frozen magnitude [+60, +120] refuted.
- E140 (9.71): own beats plan-anchored model-free triggers tuned to the same 178 plans: persistence +41.51 [+35.15, +47.69], constant velocity +59.75 [+53.47, +65.82], a learned linear observation model +69.32 [+62.72, +75.77]; robust to charging own's per-tick encoder pass. Never "model-free triggers lose in general".

**PlaNet 1.2, walker-walk (9.55, 9.63, 9.70, 9.72; E120, E124 PN, E131, E138).** Own beats a multi-step fine-tuned RSSM rival that is MORE accurate at every age (q28 0.898 [0.888, 0.908]): plain rule **+39.22 [+30.93, +47.65], MATERIAL**; window rule +8.27 [+4.22, +12.46], DIRECTION (not robust to pricing at 2 s_T). Channel: **information** (dI +32.61 [+20.21, +45.01]; timing dSHUF +6.91 [-2.04, +15.95]). The core's frozen two-channel SIZES missed (+39 against [+14, +34]; dI +32.6 against [+3, +16]; dSHUF +6.9 against [+11, +18]); sign and channel held. E131 replicated T6 on a fresh block (+34.02 [+28.27, +39.68]); E138's descriptive replication +27.55 [+14.61, +40.42]. On PlaNet the mirror also beats own by 23.2 [17.6, 28.9] (E131), through timing; "own is always the best alarm" is REFUTED in a second family. E138: at matched accuracy direction matters, through information (own12 - X2 +40.80 [+26.19, +55.29]); the d-rung (k = -4) beats own through timing (-14.26 [-27.82, -0.37]). E124 PN: tilting the trigger's threshold with plan age pays on PlaNet (+17.40 [+3.17, +31.35]) but not on TD-MPC2 walker-run (E124 TD: both tilts EQUIVALENT within m = 1.721 although the gap variance changed as designed; **the regularity law H-REG is REFUTED**).

**JEPA-WM, MetaWorld reach-wall (9.76; E141; 91.81 GPU-h).** Own - ft = +0.00765 m [+0.00644, +0.00891], own BETTER WITH MARGIN (margin 0.0022 m; pooled over 1,200 starts; fresh block +0.00787, reuse block +0.00742). The rival is a fine-tuned predictor about 3x more accurate than own (FT-ACC 0.330). **Channel: timing** (dI -0.00006 [-0.00158, +0.00146] EQUIVALENT; dJ +0.00661 [+0.00538, +0.00784]); the accurate alarm fires about twice as irregularly (gap variance 3.31 against 1.65). "Through information" is NOT licensed. The prediction-space mirror is also worse than own (-0.00114 [-0.00186, -0.00045]). **The account's frozen prediction (a tie) missed**, since own won by more than predicted. 9.76a (exploratory, after the single registered analysis): final success is not resolved (own - ft -0.027 [-0.058, +0.005], own 22.8% against 25.4%; the point favours the rival); the paper scopes the JEPA-WM claim to mean distance.

**LeWM, Reacher under pushes (9.56, 9.74; E127 L, E142): the boundary.** Own's surprise carries information about when to replan after a perturbation (I_e1 +0.0239 rad [+0.0072, +0.0411], HELD), yet no add-on policy beats the K5 clock (L-ZERO HELD twice): the trigger's information is present, its traction is absent. Own and a 5x more accurate alarm are EQUIVALENT (own e1 - e3 = -0.0037 rad [-0.0077, +0.0003], equivalent at m_L 0.015). The fine-tuned same-context rival could not be built (FT-ACC r 1.160 and 1.028: the recipe overfit), so there is no T6-against-ft cell on LeWM. **May not say** that own beats or equals the more accurate e3 on LeWM in the E127 sense, that the zeros were shown, or that the information term holds on PushT (sign replication NOT RESOLVED).

## C. The cause: drift carries the staleness information and the rhythm

**Information (9.53, 9.58, 9.59, 9.68, 9.71).** The information term `I = Y(X) - Y(SHUF_X)` is measured on TD-MPC2 (walker, hopper ck2 / ck3 / ck1, cheetah, quadruped), PlaNet walker and LeWM. On hopper ck2 the information gradient runs AGAINST accuracy along the fine-tuning axis. On hopper ck1 the mechanism is BOTH: dI +30.47 [+23.19, +37.71], dJ +21.79 [+16.13, +27.53] of T +52.26 (E140). **The mechanism sentence is "information, not timing, on ck2 and PlaNet walker; information and timing in comparable parts on ck1".** Misses: R3's size predictions fail wherever tested (E120, E126 Q, E126 C); quadruped's T6 is untestable at feasible n (stage-2 STOP, power 0.159); cheetah's I_own +51.43 [+43.77, +59.21] with ft_hi's information close behind. E127 J (9.61) did not resolve JEPA-WM's information term (+0.00009 m [-0.00160, +0.00170], cost 17.06 GPU-h against the cap of 16, a disk-quota failure); 9.76 later qualified it (on fresh starts own's surprise carries information: I_own +0.00215 [+0.00041, +0.00390]).

**Rhythm (9.78, E146).** In **12 of 12 confirmatory TD-MPC2 cells** (walker-run, cheetah-run, hopper-hop; push-free and pushed) the fine-tuned rival's inter-replan gap variance exceeds own's (sign test **p = 5e-04**; every interval excludes 0; 5% to 24% more variance; the scale-free CV agrees in 12 of 12). Descriptive: JEPA-WM's rival fires twice as irregularly (log R +0.69); PlaNet's rival +0.09; PlaNet's drift-heavier alarms (the mirror, k = -4, PF-32) fire MORE regularly than own. Along the hopper ck2 axis the Spearman rho with k is +0.36 (registered; > 0); exploratory: the gap variance falls strictly with the rung's error (8 rungs, both sides of the fitted model), so it tracks accuracy, not direction.
**Licenses:** the drift account's first timing link (accuracy -> irregularity). **Does not license** "irregularity explains the timing channel" (refuted on TD-MPC2 walker-run, 9.54; shown on PlaNet, 9.63).

**Which effect costs return depends on the planner:** information on TD-MPC2 hopper ck2 (and ck3 / PlaNet walker); both in comparable parts on hopper ck1; rhythm (timing) on PlaNet's mirror and PF alarms and on JEPA-WM, where JEPA-WM's whole advantage is timing.

## D. The account: a prospective record with hits, size misses and one abstention

**9.64, E130 (hopper ck2, n 800 per arm).** SF-ORDER (the PRIMARY) **HOLDS** prospectively: the mirror-side rungs beat own (rho(-0.5) -0.34, rho(-2) -0.68); beyond the accurate model rho(+2) is +0.36, inside (0, 1); OCs 0.82 under SF, about 0 under every rival. R-QUAD, R-ACC, R-OWN and R-GAP are REFUTED; SF is NOT REFUTED by A's rule. **NOT SUPPORTED IN SIZE** (k = +0.5 is +0.44 against SF's +0.18). The mirror REPLICATES (-35.0 against -32.1), and its advantage is INFORMATION (dI -31.2 of -35.0; share 0.89).
The k-curve: the most accurate predictor on the axis (ft_hi) is the worst alarm; value recovers in both directions, most on the mirror side (best k -2). The accuracy twin (k = +3) beats own by 10.8 against the mirror's 35: direction matters, but the registered "direction" reading is missed narrowly (LB -0.355 against -0.30). Cost 24.73 GPU-h.

**9.67, E135.** The D-LIMIT REVERSAL HELD (IUT frozen before the data): the d-dominated alarm (k = -4) beats own on hopper ck2 by 39.6 [32.0, 47.2] and ranks first of 9 alarms on the fine-tuning axis; it loses to own on walker-run ck2 by 2.6 [1.7, 3.6]. Each cell's sign was predicted by SF and Proposition B. R-OBS ("an alarm must read the observation") is REFUTED on hopper ck2. The mirror is not one head (own - mirror -23.6 / -32.2 with seeds 2 and 3; pooled -27.9 [-33.7, -22.1]). **Frozen ordering of the drift-dominated alarm above the mirror (by about 9 points, probability 0.99 under the law; registered credence 0.30) did not resolve** (+4.6 [-3.1, +12.4]).

**Misses, listed.** (i) E106: a two-factor law fitted to stored heads expected the mirrors to beat own on walker-run; they lost. (ii) E126: all seven frozen accounts expected the mirror not to beat own on hopper ck2; it won by 32. SF was *built after* both misses, with its target, rate and per-age matching chosen after the hopper result; its test of record ran on that cell. (iii) E134: SF abstained on ck1, and its signal-free statistic ranks the three hopper checkpoints largely *against* the advantage (its largest value is on the checkpoint with the smallest advantage). (iv) E131 / E138: SF's frozen PlaNet call ("own wins") fails on the total, for the mirror and for the d-rung. (v) E143: its PlaNet call (PF less informative) was NOT RESOLVED and its size missed (+16.2 predicted, +0.2 observed). (vi) E141: the JEPA-WM tie missed. (vii) The account's predicted exception (a predictor made more accurate by removing only non-persistent error should be a better alarm) was sought offline by rule and **not found** (E139's registered offline search: of 28 stored pairs with a more accurate predictor, the law called 21 own-better, abstained on 7 and called none better); the closed-loop experiment registered to test it was withdrawn as infeasible before any code or episode.

## E. The constructive alarm: weight your own error by how it persists

**9.73, E139-R (hopper ck2, push-free; 5.43 GPU-h).** **PF-WIN HELD: own - PF-32 = -87.50 [-94.58, -80.62] at s_k** (-90.33 at 2 s_k). PF-32 = `||V^T e||`, V fitted once on signal-free K3 logs, beats the planner's own surprise at matched plans. INFORMATION-DRIVEN: dI -74.2 [-82.7, -65.8], dJ -13.3. It also beats the best previous alarm on the block, k = -4, by 47.9, and ranks 1 of 10 alarms. The law's frozen in-chain prediction AGREED (D_PF -0.0777 [-0.0887, -0.0656] against frozen -0.0774 [-0.1040, -0.0553]). R-RAW ("own's raw surprise is the best own-model alarm") is REFUTED. Scope: one cell, one projection, push-free; the NIS (classical normalised innovation) comparison is static (SF level) only: classical NIS was *worse* (+0.066).

**9.75, E143 (PlaNet walker-walk).** **PF-WIN-PN HELD: own12 - PF12 = -28.62 [-37.49, -19.85]** at matched plans (n 1,600); it also beats the previous PlaNet winner (d-rung k = -4) by 18.72 [5.48, 31.03]. **TIMING-DRIVEN:** dI +0.20 [-11.86, +12.33] NOT RESOLVED; dJ -28.82 [-37.70, -20.06]; PF fires more regularly (gap variance 0.873x own's). The headline IUT (a win AND information) is **NOT HELD**: "PF's information advantage generalises" is NOT licensed.

**9.79, E145 (hopper ck2: classical rivals and the full form; cluster, about 25.6 GPU-h, the owner approved the overrun).**
- **R-T1 HELD:** PF-32 beats the classical accumulated-error trigger (CUSUM-own, kappa 0.37665 = the median own surprise on signal-free logs) by **95.24 [87.62, 102.85]** at s_k (2 s_k: 98.62 [88.07, 109.24]; unpriced 91.86 [86.83, 96.86]); frozen prediction -85 [-108, -60]: inside. **INFORMATION-DRIVEN:** dI_R -81.23 [-89.76, -72.68], dJ_R -14.01 [-20.27, -7.86]. **CUSUM-own is WORSE than own's raw surprise** (R-T1b: -7.740 [-14.334, -1.421]; frozen prediction +3 [-17, +23]: inside).
- **R-T2: the full learned weighted norm MW = `||M e||` beats PF-32 by 20.52 [14.38, 26.96]** (at 2 s_k +11.94 [+3.58, +20.76]); the registered *equivalence* (frozen prediction +2 [-11, +15]) **missed**. MW beats own by **108.02 [101.37, 114.77]** (descriptive; frozen -85 [-101, -68]: outside), INFORMATION-DRIVEN (dI -101.25 [-109.90, -92.60], dJ -6.77 [-13.12, -0.45]). **The paper prefers `||M e||`: no m to choose.**
- **C-PF HELD (hopper ck1, a second checkpoint chosen by rule):** PF-32 refitted once beats own by **8.93 [5.38, 12.46]** (at 2 s_k 8.45 [4.19, 12.70]); the frozen prediction -15 [-55, +8] was inside. The law's in-chain call (BETTER; SF-PF-C -0.1413 [-0.1761, -0.1098]) AGREES in sign; its size missed (the frozen -0.035 [-0.095, +0.010] was outside). The channel: dI_C -9.50 [-16.32, -2.60], dJ_C +0.57 [-5.16, +6.32]; the dI - dJ rule UNRESOLVED.
- Static screens (not registered sizes): exponential smoothing and plain accumulation were also worse than the raw surprise offline.
- **MAY NOT:** say "no temporal filter can" (only those tested); say CUSUM is the best temporal trigger; cite the offline screen as a closed-loop result. **ALWAYS:** PF-32 (Q = V V^T) and MW (Q = M^T M) are quadratic event triggers in the classical family with Q estimated from signal-free logs of the planner itself. R-T2 does **not** test the integrated, cost-weighted trigger of Asadi Khashooei, Antunes and Heemels (theirs integrates over the horizon and weights by cost; MW is one-step and cost-free).
- **Scope:** hopper-hop (two checkpoints), TD-MPC2, push-free, the blocks named (ck2 98200-98999; ck1 101200-101999); with E143, PlaNet for PF-32. "Next-tick error = replanning value" is still ASSUMED; PF realises the persistence clause, not the plan-predictability clause. Two hopper-hop checkpoints (plus E143's PlaNet walker) are not "tasks".

## F. Registered stops and non-results (hidden by none)

- **E128 (9.60):** PlaNet cartpole-swingup: the rival passed MC-ACC (q28 0.647), but its trigger stayed OFF TARGET after the single repair (33.77 plans against 32 +- 0.75); the study stopped before any fresh episode; a PlaNet correct zero is untested.
- **E129 (9.62):** the more accurate *independent* model could not be built (see B).
- **E127 J (9.61):** JEPA-WM's information term NOT RESOLVED; 9.76 qualifies it.
- **E126 Q / C (9.58):** quadruped stage 2 STOPPED (power 0.159); R3's cheetah magnitude (150-380) REFUTED.
- **E124 TD (9.54):** the regularity law for a trigger's age tilt REFUTED on TD-MPC2.
- **E135 (9.67):** the drift-dominated-above-mirror ordering did not resolve.

## G. Wording rules the registry sets (summary)

The paper *may* say: planning a third as often keeps about 95% of the published controller's return on walker-run and cheetah-run (69-70% on hopper-hop); a more accurate predictor of the same latents is a worse alarm in 16 of 16 registered cells across three families (exact sign test p = 3e-05); the cause is drift (information on TD-MPC2 hopper ck2, rhythm on PlaNet and JEPA-WM); and weighting the planner's own error by its persistence map is a better alarm on hopper-hop ck2 and ck1.
The paper may *not* say: "in all four families"; any statement about "tasks" from two hopper-hop checkpoints; that the law predicted ck1 or JEPA-WM or PlaNet; that PF's information advantage generalises; that irregularity explains the timing channel; that own is the best possible alarm; or any priority or novelty claim (the registry's literature check credits event-triggered MPC, intermittent control and quadratic event triggers; the learned persistence weighting is claimed only as such).
