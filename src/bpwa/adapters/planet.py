"""PlaNet (Hafner et al.; the PyTorch re-implementation used in the study is https://github.com/Kaixhin/PlaNet, release 1.2).

Latent: the RSSM state (deterministic h and stochastic s).  The alarm's error is measured in the posterior latent after encoding the
new image, against the prior rolled out open-loop along the cached actions.  The planner is CEM.

Plug-in contract:  ``encode(obs)`` = the posterior mean after one observation update (a numpy vector, h and s concatenated);
``next(z, a)`` = one prior step of the RSSM (no observation); ``plan`` = CEM returning the first ``HC`` actions and the prior states
predicted along them.  The study's PlaNet runs used a 4-ticks-per-action budget (K4) and a 12-ply window; those settings live in
experiments/planet/ of the research repository, not here.
"""
