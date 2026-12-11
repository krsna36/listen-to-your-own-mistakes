"""bpwa: event-triggered replanning for learned world-model planners.

Companion code to "Listen to Your Own Mistakes: Why World-Model Planners Trigger
Better on Their Own Errors, Not a Better Predictor's" (ICWM 2027).

Core entry points:
  - Signals & alarms: OwnAlarm, PNSEAlarm (Predicted Next-Step Error), QuadraticAlarm,
    NISAlarm, AdaRePAlarm, CusumAlarm, PFAlarm, BlendAlarm.
  - Offline fitting: fit_pnse, norm_alignment_rho (rho_M), fit_nis.
  - Executor & decomposition: run_episode (with minimum inter-event time g_min),
    prof_schedule (PROF_X), shuf_gaps (SHUF_X), price, split.
"""
from .executor import (
    AdaRePAlarm,
    BlendAlarm,
    CusumAlarm,
    EMALag1Alarm,
    Episode,
    MWAlarm,
    NISAlarm,
    OwnAlarm,
    PFAlarm,
    PNSEAlarm,
    QuadraticAlarm,
    run_episode,
)
from .fit import (
    fit_lag0_covariance,
    fit_nis,
    fit_persistence,
    fit_pnse,
    frobenius_cosine_persistence_pca,
    norm_alignment_rho,
)
from .shuffle import price, prof_schedule, shuf_gaps, split
from .signals import mw, own, pf, pnse, quadratic
from .tuning import candidate_thresholds, interpolate, match, tune_threshold

__version__ = "0.3.0"

__all__ = [
    "AdaRePAlarm",
    "BlendAlarm",
    "CusumAlarm",
    "EMALag1Alarm",
    "Episode",
    "MWAlarm",
    "NISAlarm",
    "OwnAlarm",
    "PFAlarm",
    "PNSEAlarm",
    "QuadraticAlarm",
    "candidate_thresholds",
    "fit_lag0_covariance",
    "fit_nis",
    "fit_persistence",
    "fit_pnse",
    "frobenius_cosine_persistence_pca",
    "interpolate",
    "match",
    "mw",
    "norm_alignment_rho",
    "own",
    "pf",
    "pnse",
    "price",
    "prof_schedule",
    "quadratic",
    "run_episode",
    "shuf_gaps",
    "split",
    "tune_threshold",
]
