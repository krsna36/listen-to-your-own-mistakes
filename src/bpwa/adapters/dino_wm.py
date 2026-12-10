"""DINO-WM (Zhou et al., 2025; ViTPredictor over frozen DINOv2-ViT-S/14 visual patches).

Interface contract matching :mod:`bpwa.executor`:
  - ``encode(obs)`` encodes RGB frames (224x224) with frozen DINOv2-ViT-S/14 into 256 patch tokens of dimension 384
    (plus proprioception tokens).
  - ``plan(obs, first, prev, shift)`` runs CEM over horizon H = H_max = 6 macro-steps and returns cached action chunks
    together with the ViTPredictor's own predicted patch latents ``preds``.
  - For Predicted Next-Step Error (PNSE) on visual patch latents, a channel-shared 384x384 ridge operator M_C is fit
    across patch tokens with ridge lambda = 1e-2 * tr(E_- E_-^T) / 384, and applied per patch token before computing
    the residual norm. On MetaWorld reach-wall, offline norm alignment is high (rho_M = 0.978), matching the closed-loop
    equivalence between PNSE and raw self-error.
"""
