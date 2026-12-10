"""bpwa.shuffle.label against the two registered decision rules it implements, on random intervals.

The own-better form (mirror=False) must equal E125's dec_label, and the mirror form (mirror=True) must equal
E130's dec_mirror. Both rules are transcribed below verbatim from the frozen analysis code of the research
repository (experiments/tdmpc2/e125_analyse.py::dec_label and experiments/tdmpc2/e130_analyse.py::dec_mirror).
"""
import numpy as np

from bpwa.shuffle import label


def dec_label(T, dI, dJ, D):
    """E125's rule (own better, T = own - X > 0), verbatim."""
    opposed = (dI["lo"] > 0 and dJ["hi"] < 0) or (dI["hi"] < 0 and dJ["lo"] > 0)
    if T["lo"] > 0:
        if opposed:
            return "OPPOSED"
        if dI["lo"] > 0 and D["lo"] > 0:
            return "INFORMATION-DRIVEN"
        if dJ["lo"] > 0 and D["hi"] < 0:
            return "TIMING-DRIVEN"
        if dI["lo"] > 0 and dJ["lo"] > 0:
            return "BOTH"
        return "UNRESOLVED"
    return "OPPOSED" if opposed else "NOT DECOMPOSED"


def dec_mirror(T, dI, dJ, D):
    """E130's rule (the mirror form, T = own - X < 0), verbatim."""
    opposed = (dI["hi"] < 0 and dJ["lo"] > 0) or (dI["lo"] > 0 and dJ["hi"] < 0)
    if T["hi"] < 0:
        if opposed:
            return "OPPOSED"
        if dI["hi"] < 0 and D["hi"] < 0:
            return "INFORMATION-DRIVEN"
        if dJ["hi"] < 0 and D["lo"] > 0:
            return "TIMING-DRIVEN"
        if dI["hi"] < 0 and dJ["hi"] < 0:
            return "BOTH"
        return "UNRESOLVED"
    return "OPPOSED" if opposed else "NOT DECOMPOSED"


def _interval(rng):
    a, b = sorted(rng.normal(0.0, 1.0, size=2))
    return dict(lo=float(a), hi=float(b))


def test_label_matches_both_registered_rules():
    rng = np.random.default_rng(20261203)
    seen = set()
    for _ in range(20000):
        T, dI, dJ, D = (_interval(rng) for _ in range(4))
        assert label(T, dI, dJ, D, mirror=False) == dec_label(T, dI, dJ, D)
        assert label(T, dI, dJ, D, mirror=True) == dec_mirror(T, dI, dJ, D)
        seen.add(dec_label(T, dI, dJ, D))
    # every outcome of the rule is exercised
    assert seen >= {"OPPOSED", "INFORMATION-DRIVEN", "TIMING-DRIVEN", "BOTH", "UNRESOLVED", "NOT DECOMPOSED"}
