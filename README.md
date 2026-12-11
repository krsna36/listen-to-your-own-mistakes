<div align="center">

# Listen to Your Own Mistakes

### Why World-Model Planners Trigger Better on Their Own Errors, Not a Better Predictor's

**Sai Krishna Reddy Sathi** · IBM Research, India

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

</div>

---

## The Big Picture: Human Mental Simulation, World Models vs. VLAs, and Test-Time Compute

Before you step across a wet curb or catch a slipping glass, you do not rely on a blind stimulus-response reflex. You silently simulate what happens next in your head, commit to a short sequence of movements, and **only stop to rethink when the world diverges from what you expected**.

In embodied AI today, enormous momentum sits behind reactive **Vision-Language-Action (VLA)** policies that map images directly to short action chunks. Reactive policies are fast at inference, yet they struggle whenever a robot must plan several steps ahead through unfamiliar physics, evaluate counterfactual trajectories, or adapt zero-shot to an unexpected physical disturbance. **Learned world models**—from state-space latent planners like **TD-MPC2** to pixel RSSMs like **PlaNet** and visual joint-embedding predictors like **JEPA-WM** and **DINO-WM**—give an embodied agent an internal physics simulator to think ahead online.

Their practical bottleneck is **test-time planning compute**. Running sampling-based trajectory optimization (MPPI or CEM) at every single control tick—hundreds of times per episode, or nearly two seconds per visual plan on DINO-WM—devours GPU budget even when the robot is smoothly executing an already valid plan.

The natural remedy is **cached-plan execution with event-triggered replanning**: execute an open-loop action sequence from the last plan, and call the planner again only when a **latent error trigger** detects that the cached plan is failing.

[![Big-picture simulation video: every-step planning vs. fixed clock vs. Predicted Next-Step Error (PNSE), and own residual vs. a more accurate predictor](media/big_picture_preview.gif)](media/big_picture.mp4)

> **Watch the full 1-minute real-time simulation video (no audio):** [`media/big_picture.mp4`](media/big_picture.mp4)
> *Real MuJoCo rollouts of TD-MPC2 `hopper-hop` from identical initial states, comparing every-step planning, a fixed clock, and our persistence-weighted trigger (**PNSE**)—followed by the twist at the heart of the paper: replacing the planner's own residual with a more accurate predictor's residual degrades closed-loop control at the exact same planning budget.*

---

## Our Paper's Contribution in Three Parts

When a cached open-loop plan runs inside a learned world model, three physical forces act on the latent rollout:
1. **Systematic planner model bias** — imperfect learned dynamics drift away from reality over multi-step horizons, steadily invalidating the cached plan.
2. **Physical disturbances** — external pushes or unmodeled contact dynamics knock the robot off its planned path; once realized, the offset persists.
3. **Non-physical representation jitter** — sensor noise or transient encoder fluctuations perturb $z_t$ without moving the robot.

This creates a test-time analogue of **objective mismatch**: *the error signal that best grades world accuracy is not the signal that best diagnoses cached-plan failure.*

<p align="center">
  <img src="media/fig1_hero.png" alt="Triggering on the planner's own residual vs. an accurate rival across five world-model architectures" width="92%">
</p>

### Part I — Whose Residual? Always the Planner's Own

Classical event-triggered MPC monitors deviation from the controller's own nominal rollout, whereas machine-learning intuition often reaches for a *more accurate* monitor predictor. Freeze the planner and swap *only* the monitor that decides when to replan at matched planning compute: across **five world-model architectures** (TD-MPC2, pixel PlaNet, visual JEPA-WM, visual DINO-WM, and LeWM), triggering on the planner's **own** rollout residual $e_t^{\mathrm{own}} = z_t - \hat{z}_{t|\tau}$ beats a sharper same-latent copy in **17 of 18 active conditions** (12 resolved, 5 unresolved, 1 reversal; **5 of 6** active architecture–task units):

| World Model & Task | Conditions ($>0$) | Rival Error | Own $-$ Rival [95% CI] | Dominant Channel & Boundary |
|---|---:|---:|---|---|
| **TD-MPC2** (`hopper`, `walker`, `cheetah`; clean & 25–125 N pushes) | **14 / 14** (9 res.) | 0.68–0.90x | Hopper **+52.3 to +58.7**; Walker **+1.1 to +6.4** | Info & timing (12/12 rival more irregular) |
| **PlaNet** (`walker-walk`, 64x64 pixels) | **1 / 1** (+rep.) | 0.90x | **+39.2** [+30.9, +47.7] (rep. **+34.0**) | State association ($\Delta I = +32.6$) |
| **PlaNet** (`cheetah-run`, 64x64 pixels) | **0 / 1** (reversal) | 0.60x | **-12.9** [-18.6, -7.2] | **Sole reversal:** rival spaced replans more evenly ($r_{\mathrm{var}}=0.944<1$); 4-step clock beats both |
| **JEPA-WM** (MetaWorld `reach-wall`, `AdaLN`) | **1 / 1** | 0.33x | **+7.7 mm** [+6.4, +8.9] distance | Timing ($r_{\mathrm{var}}=2.00\times$); success unresolved |
| **DINO-WM** (MetaWorld `reach-wall`, `ViTPredictor`) | **1 / 1** | 0.36x | **+10.8 mm** [+8.9, +12.7] & **+7.2 pp** success | Timing ($r_{\mathrm{var}}=1.59\times$); **beats fixed-clock hull by +5.2 mm** |
| **LeWM** (pushed `Reacher`, null boundary) | Equivalent | 0.20x | +0.004 rad (statistically equivalent) | Negative replanning headroom (5-step 82% vs. 1-step 26%) |

**Why?** Any same-latent monitor splits the planner's residual identically:

$$e_t^{\mathrm{own}} = \underbrace{\big(\hat{z}_{t|\tau}^X - \hat{z}_{t|\tau}\big)}_{\text{plan-time drift offset } d_{t|\tau}} + \underbrace{\big(z_t - \hat{z}_{t|\tau}^X\big)}_{\text{rival residual } e_t^X}.$$

Training a monitor for accuracy strips systematic planner drift $d_{t|\tau}$, degrading state association ($\Delta I$) and inter-event regularity ($\Delta T$). Enforcing a **minimum inter-event time** (MIET, $g_{\min}=2$) fails to rescue the sharper rival on both TD-MPC2 (`+61.2` check-free / `+83.0` check-charged) and DINO-WM distance (`+7.2 mm`, while narrowing binary success to `+1.3 pp` unresolved), and the advantage persists across planning budgets (125, 178, and 250 plans/episode)—even at matched inter-event variance ($r_{\mathrm{var}}=0.997$).

---

### Part II — Which Quadratic Metric $Q$? Predicted Next-Step Error ($\mathrm{PNSE} = \|\hat{M}e_t\|_2$)

In high-dimensional learned latents, unweighted Euclidean self-error ($Q = I$) still mixes compounding physical drift with transient representation jitter. Unifying zero-retraining offline latent triggers inside the quadratic family $\psi_Q(e_t) = (e_t^\top Q e_t)^{1/2}$:
- **Statistical whitening** ($Q = \hat{\Sigma}^{-1}$ or $\hat{\Sigma}_m^{-1}$, pooled/per-age NIS) amplifies low-variance jitter and flattens the age-growing drift ramp.
- **First-order critic-gradient sensitivity** ($Q_V = \mathbb{E}[J_Q^\top J_Q]$) weights instantaneous value sensitivity, including transient directions that self-damp.
- **Predicted Next-Step Error (PNSE, ours)** fits one offline ridge lag-1 persistence map $\hat{M}$ from offline fixed-clock logs (zero rewards, zero labels, zero retraining):

$$\hat{M} = \arg\min_{M} \sum_{(t,\tau)} \big\|e_{t+1}^{\mathrm{own}} - M e_t^{\mathrm{own}}\big\|_2^2 + \lambda \|M\|_F^2, \qquad \mathrm{PNSE}(e_t) = \|\hat{M} e_t\|_2.$$

At test time, PNSE costs **one matrix-vector multiply** (`0.3 ms` peak on A100) and outperforms every competing metric and trigger class across TD-MPC2:
- **Beats every rival class on `hopper-hop` ck2:** pooled NIS (**+184.9**), temporal CUSUM (**+115.8**), raw self-error (**+108.0**; **+63.1** pooled across ck2/ck3), matched-budget AdaReP (**+105.4**), equal-cost critic gradient $Q_V$ (**+27.6**), and rank-32 truncation (**+20.5**).
- **Beats every rival class on `walker-run` ck2:** per-age NIS (**+12.3**), matched-budget AdaReP (**+3.8**), clean raw self-error (**+2.9** on ck2; **+1.4** pooled), critic gradient $Q_V$ (**+2.1**), and **out-of-distribution 50 N physical pushes** using the *push-free* $\hat{M}$ (**+6.9** charged, 0.4% fall rate).
- **Real GPU speedup:** Sparse 3-iteration planning ($H=6$) delivers a **2.7–2.9x wall-clock speedup** over every-step 6-iteration planning on NVIDIA A100-80GB (**6.45–6.91 s** vs. **18.67 s/episode**). PNSE adds **+4.1%** overhead over raw self-error (`6.91 s` vs. `6.64 s`) while recovering **+108** return points on hopper and retaining **89.3%** (`hopper`), **97.1%** (`walker`), and **96.6%** (`cheetah`) of every-step return.

<p align="center">
  <img src="media/fig4_rivals.png" alt="PNSE vs. every rival trigger class across TD-MPC2 hopper-hop, walker-run, and unseen 50 N pushes" width="92%">
</p>

---

### Part III — When to Trigger vs. Keep a Clock

Before closed-loop deployment, a single offline scalar—**data-weighted norm alignment** $\rho_M = \mathrm{corr}(\|\hat{M}e\|_2, \|e\|_2)$—identifies low-alignment regimes where PNSE shines (`hopper` ck2: $\rho_M = 0.855$) vs. high-alignment regimes where PNSE matches raw self-error (PlaNet `walker`: $0.988$; DINO-WM: $0.978$, equivalent within $\pm 4$ mm). Charging every trigger for its measured check latency yields a compute-honest deployment guide:

| Planner & Regime | Offline $\rho_M$ | Recommended Policy | Matched-Compute Evidence | Key Operational Trade-Off |
|---|---|---|---|---|
| **TD-MPC2 `hopper-hop`** | 0.86–0.92 | **PNSE ($\|\hat{M}e_t\|_2$)** | +63.1 vs. raw (pooled); 89.3% return on 36% time (2.70x GPU speedup) | 2-iter every-step gets 93.0% (2.3x lower peak latency, slower episode) |
| **TD-MPC2 `walker-run`** | 0.95–0.96 | **PNSE ($\|\hat{M}e_t\|_2$)** | 97.1% return; beats raw clean (+1.4) & 50 N pushes (+6.9), NIS, AdaReP, $Q_V$ | Peak per-tick latency equals one full replan (37.7 ms) |
| **TD-MPC2 `cheetah-run`** | 0.93–0.94 | **PNSE or 2-iter** | 96.6% return on 36% time; matches raw within 1% & ties 2-iter | Prefer 2-iter every-step when hard peak-latency cap binds |
| **DINO-WM `reach-wall`** | 0.978 | **Raw self-error** | Beats clock hull (+5.2 mm), rival (+10.8 mm / +7.2 pp), MIET rival (+7.2 mm) | High alignment: PNSE statistically equivalent to raw self-error (-1.1 mm) |
| **PlaNet (`walker`, `cheetah`)** | 0.97–0.99 | **Shaped / fixed clock** | 4-step clock beats unconstrained triggers by 40–89 pts; shaped clock +9.9 | Unbatched rollout check cost erodes gains; shallow CEM collapses |
| **LeWM `Reacher`** | Neg. headroom | **5-step fixed clock** | 5-step hits 82% vs. 26% every-step; own and 5x rival equivalent | Frequent replanning harms receding-horizon CEM |
| **Heavy obs. noise ($\sigma=0.05$)** | Jitter-dom. | **Clock or 2-iter** | Raw (-58.3) & CUSUM (-54.5) collapse; noisy PNSE recovers 83% (+48.4) | Still trails clock (-9.9) & 2-iter (+22.1 plan-eqs); hopper unstable |

---

## Quick Start

### Install & Verify (CPU, seconds, no GPU required)

```bash
git clone https://github.com/krsna36/listen-to-your-own-mistakes.git
cd listen-to-your-own-mistakes
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest                              # runs all unit, record-checksum, and statistical tests
python scripts/reproduce_tables.py  # recomputes core paper tables from data/
```

To also verify tick-by-tick signal reconstruction against stored TD-MPC2 logs, point `BPWA_TDMPC2_CKPT` at an upstream released 5M TD-MPC2 checkpoint (`hopper-hop-2.pt`, not redistributed here):

```bash
BPWA_TDMPC2_CKPT=/path/to/hopper-hop-2.pt pytest tests/test_stored_records.py -v
```

### Minimal PNSE Usage (Full 4-Step Workflow)

Run the self-contained CPU demo (`examples/quickstart_pnse.py`, ~1 second) or drop the 4-step workflow straight into your own world-model planner (`encode(obs) -> z` and `plan(obs, ...) -> (actions, prev, preds)`):

```bash
python examples/quickstart_pnse.py
```

```python
import numpy as np
from bpwa import fit_pnse, norm_alignment_rho, pnse, PNSEAlarm, run_episode, tune_threshold

# 1. Collect offline fixed-clock residual logs (zero rewards, zero labels)
logs = [run_episode(env, planner, ep, clock=3, hc=6, log_errors=True) for ep in range(40)]
E_list, pt_list = [e.errors for e in logs], [e.plan_t for e in logs]

# 2. Fit lag-1 persistence map M and check offline norm alignment rho_M
M = fit_pnse(E_list, pt_list)["M"]
print(f"Offline norm alignment rho_M = {norm_alignment_rho(M, E_list):.3f}")

# 3. Tune threshold theta to match your target replanning budget (no rewards used)
valid_e = np.concatenate([E[~np.isnan(E[:, 0])] for E in E_list], axis=0)
theta = tune_threshold(env, planner, lambda: PNSEAlarm(M=M), tune_eps=range(100, 130),
                       target_plans=178, step0_signal=[pnse(v, M) for v in valid_e])["theta"]

# 4. Deploy online: one matrix-vector multiply per tick (optional MIET g_min >= 1)
episode = run_episode(env, planner, ep=200, alarm=PNSEAlarm(M=M), theta=theta, g_min=1, hc=6)
print(f"Return: {episode.ret:.1f} using {episode.nplan} plans")
```

---

## Simulation Video & Visual Gallery

All videos are real simulation rollouts (no audio). Click any preview GIF to open the full 1080p/720p MP4.

| Preview (click for full MP4) | What It Shows | Source |
|---|---|---|
| [![Big-picture comparison](media/big_picture_preview.gif)](media/big_picture.mp4) | **The Big Picture (~66 s, 1080p):** Every-step planning vs. fixed clock vs. PNSE on `hopper-hop` from one start, followed by the own-vs.-accurate twist. | [`media/big_picture.mp4`](media/big_picture.mp4) |
| [![Own vs accurate predictor on hopper-hop](media/videos/hopper_own_vs_accurate_preview.gif)](media/videos/hopper_own_vs_accurate.mp4) | **Own Residual vs. Accurate Rival (28 s, 1080p):** Side-by-side real-time `hopper-hop` episode at matched planning rate with live error traces and thresholds. | [`media/videos/hopper_own_vs_accurate.mp4`](media/videos/hopper_own_vs_accurate.mp4) |
| [![Walker under 50 N physical pushes](media/videos/walker_push_illustrative_preview.gif)](media/videos/walker_push_illustrative.mp4) | **Physical Push Disturbances (18 s, 720p, illustrative):** `walker-run` under 50 N torso impulses showing force onset arrows and triggered replanning. | [`media/videos/walker_push_illustrative.mp4`](media/videos/walker_push_illustrative.mp4) |

Paper figures (`media/fig1_hero.png`, `media/fig2_cross_family.png`, `media/fig3_mechanism.png`, `media/fig4_rivals.png`, `media/fig_frugality.png`, `media/fig_push_snapshots.png`) and task renders are indexed in [`media/README.md`](media/README.md).

---

## Repository Structure

```text
src/bpwa/       Core library: PNSE, quadratic/NIS/AdaReP/CUSUM/PF triggers, ridge persistence fit &
                norm_alignment_rho diagnostic, cached-plan executor (with MIET g_min & log_errors),
                matched-budget tuning (tune_threshold), PROF_X / SHUF_X decomposition, paired
                bootstrap & REML statistics, and world-model adapters (TD-MPC2, PlaNet, JEPA-WM, DINO-WM, LeWM).
examples/       quickstart_pnse.py: runnable ~1 s CPU end-to-end 4-step PNSE practitioner demo.
data/           Per-cell & per-episode summary CSVs, fitted M / V matrices (with SHA-256 sums),
                and stored-episode fixtures for CPU verification.
scripts/        reproduce_tables.py and fit_from_collection.py.
tests/          Unit tests, statistical checks, and stored-record signal reconstruction tests.
docs/           method.md, math.md, results.md, experiments.md, reproduce.md.
provenance/     REGISTRY.md mapping every paper claim to its pre-specified study ID.
media/          Paper figures, real-time simulation videos (MP4 + GIF previews), and task renders.
```

---

## Citation

```bibtex
@misc{sathi2026listen,
  title  = {Listen to Your Own Mistakes: Why World-Model Planners Trigger Better on Their Own Errors, Not a Better Predictor's},
  author = {Sai Krishna Reddy Sathi},
  year   = {2026},
  note   = {IBM Research, India. Code and rollout videos: https://github.com/krsna36/listen-to-your-own-mistakes}
}
```

Machine-readable metadata is also provided in [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE) — Copyright (c) 2026 Sai Krishna Reddy Sathi.
