"""Statistics against registered numbers, from the released tables in data/."""
import csv
import gzip
import math

import numpy as np
import pytest

from bpwa import stats as ST


def _cells(data_dir):
    with open(data_dir / "cells_e144.csv") as f:
        return list(csv.DictReader(f))


def test_sign_test_16_of_16_is_the_registered_p():
    r = ST.sign_test([1.0] * 16)
    assert r["n"] == 16 and r["positive"] == 16 and r["p"] == pytest.approx(3.0517578125e-05, rel=1e-12)
    assert ST.sign_test([1.0] * 15)["p"] == pytest.approx(6.103515625e-05, rel=1e-12)       # hopper ck2 excluded: 15 of 15
    assert ST.sign_test([1.0] * 9)["p"] == pytest.approx(0.00390625)                        # E144's all-primary stratum, 9 of 9
    assert ST.sign_test([1.0] * 8)["p"] == pytest.approx(0.0078125)                         # TD-MPC2 only, 8 of 8
    assert ST.sign_test([1, 1, 1, 0.0, -1, 1.0])["zeros"] == 1


def test_the_16_cells_in_the_table_are_all_positive_and_reproduce_the_registered_sign_test(data_dir):
    cells = [c for c in _cells(data_dir) if c["in_16_cell_sign_test"] == "1"]
    assert len(cells) == 16
    oriented = [float(c["point"]) * float(c["orient"]) for c in cells]
    assert ST.sign_test(oriented)["p"] == pytest.approx(3.0517578125e-05)
    fam = {c["family"] for c in cells}
    assert fam == {"TD-MPC2", "PlaNet", "JEPA-WM"}
    # the strata of the registered test: 10 push-free (9 primary + E141), 6 pushed
    assert sum(1 for c in cells if c["stratum"] == "pushed") == 6


def test_a_cell_mean_is_reproduced_from_the_per_id_table(data_dir):
    """The per-id paired differences average to the registered point (the E137 hard guard: 1e-9 relative)."""
    cells = {"%s %s" % (c["study"], c["id"]): c for c in _cells(data_dir)}
    sums, ns = {}, {}
    with gzip.open(data_dir / "per_id_e144.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            k = row["cell_key"]
            sums[k] = sums.get(k, 0.0) + float(row["d"])
            ns[k] = ns.get(k, 0) + 1
    assert set(sums) == set(cells)
    for k, c in cells.items():
        assert ns[k] == int(c["n"])
        assert sums[k] / ns[k] == pytest.approx(float(c["point"]), rel=1e-7, abs=1e-9), k


def test_dz_is_mean_over_paired_sd(data_dir):
    cells = {"%s %s" % (c["study"], c["id"]): c for c in _cells(data_dir)}
    d = {}
    with gzip.open(data_dir / "per_id_e144.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            d.setdefault(row["cell_key"], []).append(float(row["d"]))
    for k in ("E134 hopper-hop ck1", "E120 PlaNet walker-walk", "E141 JEPA-WM reach-wall"):
        c = cells[k]
        sd = float(np.std(d[k], ddof=1))
        z, zse = ST.dz(float(c["point"]), float(c["se"]), sd)
        assert z == pytest.approx(float(c["dz"]), rel=1e-6)
        assert zse == pytest.approx(float(c["dz_se"]), rel=1e-6)


def test_reml_of_the_eight_td_mpc2_cells_in_percent_of_budget(data_dir):
    """E137's registered primary stratum in % of the planning budget: REML mu 17.13, tau^2 685.4, HKSJ [-4.90, 39.16] (SPEC 9.77 / E144 re-run)."""
    want = ["E100 walker-run ck2", "E100 walker-run ck3", "E110 walker-run ck1", "E118 cheetah-run ck2", "E118 cheetah-run ck3",
            "E123 hopper-hop ck2", "E123 hopper-hop ck3", "E134 hopper-hop ck1"]
    cells = {"%s %s" % (c["study"], c["id"]): c for c in _cells(data_dir)}
    y = [float(cells[k]["pct"]) for k in want]
    v = [float(cells[k]["pct_se"]) ** 2 for k in want]
    m = ST.re_model(y, v, "REML")
    assert m["mu"] == pytest.approx(17.128448323163997, rel=1e-6)
    assert m["tau2"] == pytest.approx(685.4015208326807, rel=1e-6)
    assert m["hk"][0] == pytest.approx(-4.902659714653897, rel=1e-6) and m["hk"][1] == pytest.approx(39.159556360981895, rel=1e-6)
    assert m["pi"][0] == pytest.approx(-50.87087818583909, rel=1e-5)
    dl = ST.re_model(y, v, "DL")
    assert dl["tau2"] == pytest.approx(232.29795987493023, rel=1e-6) and dl["mu"] == pytest.approx(17.138497233606255, rel=1e-6)


def test_reml_of_the_eight_td_mpc2_cells_in_dz(data_dir):
    """E144's TD-MPC2-only REML in d_z: +0.272 [+0.003, +0.541] (SPEC 9.77)."""
    want = ["E100 walker-run ck2", "E100 walker-run ck3", "E110 walker-run ck1", "E118 cheetah-run ck2", "E118 cheetah-run ck3",
            "E123 hopper-hop ck2", "E123 hopper-hop ck3", "E134 hopper-hop ck1"]
    cells = {"%s %s" % (c["study"], c["id"]): c for c in _cells(data_dir)}
    y = [float(cells[k]["dz"]) for k in want]
    v = [float(cells[k]["dz_se"]) ** 2 for k in want]
    m = ST.re_model(y, v, "REML")
    assert round(m["mu"], 3) == 0.272
    assert round(m["hk"][0], 3) == 0.003 and round(m["hk"][1], 3) == 0.541


def test_fixed_effect_and_dl_on_a_hand_case():
    y, v = [1.0, 3.0], [1.0, 1.0]
    fe = ST.fixed_effect(y, v)
    assert fe["mu"] == 2.0 and fe["Q"] == pytest.approx(2.0) and fe["df"] == 1
    assert ST.dl_tau2(y, v) == pytest.approx(max(0.0, (2.0 - 1) / (2.0 - 2.0 / 2.0)))


def test_pair_bootstrap_is_paired_and_reproducible():
    rng0 = np.random.default_rng(5)
    a = rng0.normal(size=200)
    b = a + 1.0                                     # b - a is exactly 1 for every episode
    p1, d1 = ST.pair_bootstrap({"a": a, "b": b}, 2000, np.random.default_rng(1))
    p2, d2 = ST.pair_bootstrap({"a": a, "b": b}, 2000, np.random.default_rng(1))
    assert np.array_equal(d1["a"], d2["a"])
    assert np.allclose(d1["b"] - d1["a"], 200.0)    # pairing: every draw of the sum difference is exactly n
    assert p1["b"] - p1["a"] == pytest.approx(200.0)


def test_pair_bootstrap_resamples_whole_pairs():
    v = np.zeros(10); v[0], v[1] = 1.0, 100.0       # one swap pair (0, 1) carrying 101, the others 0
    pts, dr = ST.pair_bootstrap({"v": v}, 500, np.random.default_rng(0))
    assert set(np.unique(dr["v"] % 101)) == {0.0}   # sums are multiples of the pair total only


def test_summ_has_95_and_90_intervals():
    s = ST.summ(1.0, np.linspace(0, 2, 1001))
    assert s["lo"] < s["lo90"] < 1.0 < s["hi90"] < s["hi"]
    assert s["se"] > 0


def test_equivalence():
    s = dict(lo90=-0.3, hi90=0.4)
    assert ST.equivalent(s, 0.5) and not ST.equivalent(s, 0.35)
    assert ST.tost_p(0.0, 0.1, 0.5) < 0.001
    assert ST.tost_p(0.4, 0.2, 0.5) > 0.2


def test_contrast_matches_a_hand_computation_and_recovers_the_registered_own_minus_pf32(data_dir):
    """E139-R's PF-WIN: own - PF-32 = -87.50 [-94.58, -80.62] at s_k = 1.598174 on block 98200-98999, from the per-episode arm table."""
    rows = {}
    with open(data_dir / "e145_arms.csv") as f:
        for r in csv.DictReader(f):
            if r["cell"] == "ck2" and r["arm"] in ("own", "pf32"):
                rows.setdefault(r["arm"], {})[int(r["ep"])] = (float(r["ret"]), float(r["nplan"]))
    eps = sorted(rows["own"])
    assert eps == list(range(98200, 99000)) and sorted(rows["pf32"]) == eps
    ro, no = (np.array([rows["own"][e][i] for e in eps]) for i in (0, 1))
    rp, npf = (np.array([rows["pf32"][e][i] for e in eps]) for i in (0, 1))
    s_k = 1.5981743711
    c = ST.contrast(ro, no, rp, npf, s_k, n_boot=20000, seed=7)
    assert c["point"] == pytest.approx(-87.50, abs=0.01)
    assert c["lo"] == pytest.approx(-94.58, abs=0.6) and c["hi"] == pytest.approx(-80.62, abs=0.6)
