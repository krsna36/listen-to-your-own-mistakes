# Media

Real simulation videos, upgraded ICWM 2027 figures, and task renders accompanying *Listen to Your Own Mistakes: Why World-Model Planners Trigger Better on Their Own Errors, Not a Better Predictor's*.

Figures use a colorblind-safe Okabe-Ito palette: planner's own residual in vermillion, accurate rival in deep blue, Predicted Next-Step Error (PNSE) in bluish green, fixed clock in sky blue, and every-step reference in neutral dark grey.

| File | What It Shows |
|---|---|
| `big_picture.mp4` (+ `big_picture_preview.gif`) | Real-time 1080p simulation (~66 s, no audio) comparing every-step planning, a fixed schedule, and **PNSE** on TD-MPC2 `hopper-hop` from identical initial states, followed by the own-residual vs. accurate-rival comparison and summary cards (`17 of 18` active conditions, `2.70x` GPU speedup). |
| `videos/hopper_own_vs_accurate.mp4` (+ `_preview.gif`) | Full 500-tick real-time `hopper-hop` episode pair at matched planning rate comparing the planner's own residual against a sharper same-latent predictor, with live error traces and thresholds. |
| `videos/walker_push_illustrative.mp4` (+ `_preview.gif`) | Illustrative `walker-run` rollout under 50 N torso impulses showing force onset arrows and triggered replanning. |
| `fig1_hero.png` / `.pdf` | Cached-plan rollout diagram and cross-family summary across five world-model architectures (TD-MPC2, PlaNet, JEPA-WM, DINO-WM, LeWM). |
| `fig2_cross_family.png` / `.pdf` | Six embodied task renders, 18-condition forest plot (5/6 architecture-task units), and six practitioner rivals on `hopper-hop` (including MIET $g_{\min}=2$). |
| `fig3_mechanism.png` / `.pdf` | Real `hopper-hop` rollout traces, state-association vs. total-timing split ($\Delta I$ vs. $\Delta T$), and linear displacement ray ($k=-1,-4$ beating raw self-error). |
| `fig4_rivals.png` / `.pdf` | Predicted Next-Step Error (PNSE) vs. every competing metric and trigger class across TD-MPC2 `hopper-hop` and `walker-run` (including unseen 50 N physical pushes). |
| `fig_frugality.png` / `.pdf` | TD-MPC2 compute-return frontiers across three tasks plus interleaved NVIDIA A100-80GB deployment wall-clock latency (`2.70x` speedup). |
| `fig_push_snapshots.png` / `.pdf` | Physical push-disturbance snapshots on `walker-run` (25 N, 50 N) and `cheetah-run` (125 N). |
| `renders/*.png` | Rendered task snapshots across all five world-model families. |
