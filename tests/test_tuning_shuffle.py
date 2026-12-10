"""Matched-plan tuning against the stored E145 selections, and SHUF algebra."""
import numpy as np
import pytest

from bpwa import shuffle as H
from bpwa import tuning as TU

# The stored tables of E145's step A (results/e145/e145_report.txt, 'THE TUNING ...'); the selected thresholds are the registered ones.
CUSUM_A = [(0.00786, 188.96), (0.02042, 181.61), (0.04323, 180.56), (0.096268, 171.0), (0.162516, 160.41), (0.246118, 147.13), (0.3602, 145.84),
           (0.513762, 131.14), (0.714174, 120.64), (1.07625, 109.96), (1.72455, 98.61), (2.39915, 94.22)]
MW_A = [(0.173411, 278.74), (0.207374, 229.2), (0.246587, 199.29), (0.293833, 176.6), (0.354806, 158.24), (0.444134, 139.64), (0.595248, 129.09),
        (0.972854, 112.44), (1.3822, 92.47)]
PFC_A = [(0.024309, 320.46), (0.0304917, 290.33), (0.037285, 243.14), (0.0467875, 204.15), (0.0571792, 167.57), (0.0656815, 147.31),
         (0.0794892, 128.28), (0.0999481, 117.06), (0.136376, 105.42)]


@pytest.mark.parametrize("grid,want", [(CUSUM_A, 0.0535664), (MW_A, 0.290672), (PFC_A, 0.0540009)])
def test_interpolation_reproduces_the_registered_selection(grid, want):
    ip = TU.interpolate(grid, 178)
    assert ip["matched"]
    assert ip["par"] == pytest.approx(want, abs=6e-6)   # E145 stores 6 significant digits


def test_interpolation_off_target_returns_the_nearest_setting():
    ip = TU.interpolate([(0.1, 300.0), (0.2, 250.0)], 178)
    assert not ip["matched"] and ip["par"] == 0.2


def test_match_uses_a2_only_when_a_does_not_bracket():
    out = TU.match([(0.1, 300.0), (0.2, 250.0)], [(0.4, 200.0), (0.8, 160.0)])
    assert out["a2"] and out["on_target"]
    out2 = TU.match([(0.1, 200.0), (0.2, 150.0)])
    assert not out2["a2"]


def test_candidate_thresholds_are_rounded_increasing():
    th = TU.candidate_thresholds(list(np.linspace(0.01, 1.0, 1000)))
    assert th == sorted(th) and all(round(t, 5) == t for t in th)


def test_partner_is_an_involution_on_swap_pairs():
    for ep in range(98200, 98240):
        assert H.partner(H.partner(ep, 98200), 98200) == ep
        assert H.partner(ep, 98200) != ep


def test_shuf_gaps_roundtrip_on_a_real_schedule(log0_episodes):
    t = log0_episodes[0]["plan_t"]
    # the K3 plan ticks end at 498 (>= 494): a valid schedule
    gaps = H.shuf_gaps(t)
    assert gaps[-1] == H.HC and all(g == 3 for g in gaps[:-1])
    assert H.replay_ticks(gaps) == t


def test_bad_schedule_is_refused():
    with pytest.raises(ValueError):
        H.check_schedule([0, 10, 20])


def test_information_split_identity_and_label():
    rng = np.random.default_rng(0)
    own, sown, x, sx = (rng.normal(size=800) + m for m in (0.0, -3.0, -1.0, -2.0))
    d = H.split(own, sown, x, sx)
    assert d["T6"] == pytest.approx(d["dI"] + d["dJ"])
    iv = lambda a, b: dict(lo=a, hi=b)
    assert H.label(iv(10, 20), iv(8, 18), iv(0, 3), iv(5, 15)) == "INFORMATION-DRIVEN"
    assert H.label(iv(10, 20), iv(-1, 3), iv(8, 18), iv(-15, -5)) == "TIMING-DRIVEN"
    assert H.label(iv(10, 20), iv(2, 8), iv(2, 8), iv(-3, 3)) == "BOTH"
    assert H.label(iv(10, 20), iv(2, 8), iv(-8, -2), iv(1, 9)) == "OPPOSED"
    assert H.label(iv(-5, 5), iv(2, 8), iv(2, 8), iv(-3, 3)) == "NOT DECOMPOSED"


def test_price():
    assert H.price([10.0], [5.0], 2.0)[0] == 0.0
