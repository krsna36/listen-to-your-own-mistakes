"""LeWM (https://github.com/lucas-maes/le-wm, built on https://github.com/galilai-group/stable-worldmodel).

Latent: the encoder's embedding; dynamics: the action-conditioned predictor.  The planner is CEM on Reacher under pushes.

Plug-in contract as in :mod:`bpwa.adapters.jepa_wm`.  In the paper LeWM is the boundary case: replanning does not pay with the
published planner (no add-on policy beats the fixed clock), and the planner's own alarm and a 5x more accurate alarm are equivalent.
"""
