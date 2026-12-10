#!/usr/bin/env python
"""Recompute the headline numbers of the paper from the released tables in data/ (no checkpoint, no GPU, a few seconds).

    python scripts/reproduce_tables.py            # prints every table with the registered value beside it
    python scripts/reproduce_tables.py --boot 100000   # the registered bootstrap size (a minute)

What is recomputed, and from what:
  A. the cross-family sign test (16 of 16, p = 3.05e-5)                   data/cells_e144.csv
  B. per-family median d_z; TD-MPC2 random-effects pooling (REML, HKSJ)    data/cells_e144.csv
  C. every cell's registered point reproduced from its per-id differences    data/per_id_e144.csv.gz
  D. the hopper-hop ck2 alarm contrasts of E139-R / E145 (own, PF-32, ||M e||, CUSUM) and the information split
     (swap-pair bootstrap on per-episode returns and plan counts)           data/e145_arms.csv
  E. hopper-hop ck1: own - PF-32 (refitted once)                            data/e145_arms.csv

Intervals recomputed here use a fresh bootstrap (default 20,000 draws, seed 7), so they match the registered ones (100,000 draws, the
registered seeds) to about 0.1-0.5 points, not to the last digit; points are exact.
"""
import argparse
import csv
import gzip
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from bpwa import shuffle as H   # noqa: E402
from bpwa import stats as ST    # noqa: E402

DATA = os.path.join(ROOT, "data")
S_K_CK2, S_K_CK1 = 1.5981743711, 0.3634124321      # E123's / E134's clock chords: the price of a plan (return per plan), SPEC 9.53 / 9.69
TD8 = ["E100 walker-run ck2", "E100 walker-run ck3", "E110 walker-run ck1", "E118 cheetah-run ck2", "E118 cheetah-run ck3",
       "E123 hopper-hop ck2", "E123 hopper-hop ck3", "E134 hopper-hop ck1"]


def load_cells():
    with open(os.path.join(DATA, "cells_e144.csv")) as f:
        return {"%s %s" % (c["study"], c["id"]): c for c in csv.DictReader(f)}


def table_ab(cells):
    sixteen = [c for c in cells.values() if c["in_16_cell_sign_test"] == "1"]
    st = ST.sign_test([float(c["point"]) * float(c["orient"]) for c in sixteen])
    print("A. cross-family sign test: %d of %d cells positive, exact two-sided p = %.4g   (registered: 16 of 16, p = 3.05e-05)" % (st["positive"], st["n"], st["p"]))
    ex = [c for c in sixteen if not (c["task"] == "hopper-hop" and c["ck"] == "2")]
    st2 = ST.sign_test([float(c["point"]) for c in ex])
    print("   hopper ck2 excluded: %d of %d, p = %.4g   (registered: 15 of 15, p = 6.10e-05)" % (st2["positive"], st2["n"], st2["p"]))
    print("B. median d_z per family over the 16 cells (registered E144 'all' strata also include other rivals, so only the 16 are shown):")
    for fam in ("TD-MPC2", "PlaNet", "JEPA-WM"):
        z = [float(c["dz"]) for c in sixteen if c["family"] == fam]
        print("   %-8s k = %2d  median d_z %+.3f  range [%+.3f, %+.3f]" % (fam, len(z), np.median(z), min(z), max(z)))
    y = [float(cells[k]["dz"]) for k in TD8]
    v = [float(cells[k]["dz_se"]) ** 2 for k in TD8]
    m = ST.re_model(y, v, "REML")
    print("   TD-MPC2 only (k = 8) REML in d_z: %+.3f HKSJ [%+.3f, %+.3f] prediction interval [%+.2f, %+.2f]   (registered: +0.272 [+0.003, +0.541], PI [-0.56, +1.10])" %
          (m["mu"], m["hk"][0], m["hk"][1], m["pi"][0], m["pi"][1]))
    y = [float(cells[k]["pct"]) for k in TD8]
    v = [float(cells[k]["pct_se"]) ** 2 for k in TD8]
    m = ST.re_model(y, v, "REML")
    print("   TD-MPC2 only REML in %% of the planning budget: %+.2f HKSJ [%+.2f, %+.2f]   (registered: +17.13 [-4.90, +39.16]; unstable unit, appendix only)" %
          (m["mu"], m["hk"][0], m["hk"][1]))


def table_c(cells):
    sums, ns = {}, {}
    with gzip.open(os.path.join(DATA, "per_id_e144.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            sums[r["cell_key"]] = sums.get(r["cell_key"], 0.0) + float(r["d"])
            ns[r["cell_key"]] = ns.get(r["cell_key"], 0) + 1
    worst = max(abs(sums[k] / ns[k] - float(cells[k]["point"])) / max(1.0, abs(float(cells[k]["point"]))) for k in cells)
    print("C. %d cells: every registered point reproduced from its per-id paired differences, worst relative miss %.1e   (the E137 guard allows 1e-9)" % (len(cells), worst))


def arms():
    out = {}
    with open(os.path.join(DATA, "e145_arms.csv")) as f:
        for r in csv.DictReader(f):
            out.setdefault((r["cell"], r["arm"]), {})[int(r["ep"])] = (float(r["ret"]), float(r["nplan"]))
    res = {}
    for k, d in out.items():
        eps = sorted(d)
        res[k] = (np.array([d[e][0] for e in eps]), np.array([d[e][1] for e in eps]), eps)
    return res


def fmt(c):
    return "%+.2f [%+.2f, %+.2f]" % (c["point"], c["lo"], c["hi"])


def table_de(boot):
    A = arms()
    P = lambda cell, arm, s: H.price(A[(cell, arm)][0], A[(cell, arm)][1], s)
    s = S_K_CK2
    print("D. hopper-hop ck2, block 98200-98999 (n = 800), priced T = return - %.4f x plans; %d bootstrap draws" % (s, boot))
    # every row is T(first) - T(second), the registry's own orientation (a negative value: the second is the better alarm)
    rows = [("own - PF-32", "own", "pf32", "-87.50 [-94.58, -80.62]   (E139-R, PF-WIN)"),
            ("CUSUM - PF-32", "cusum", "pf32", "-95.240 [-102.850, -87.624]   (E145 R-T1: PF-32 beats CUSUM by 95.2)"),
            ("MW - PF-32", "mw", "pf32", "+20.524 [+14.379, +26.962]   (E145 R-T2: ||Me|| beats PF-32 by 20.5)"),
            ("own - MW", "own", "mw", "-108.023 [-114.774, -101.366]   (E145, descriptive)"),
            ("CUSUM - own", "cusum", "own", "-7.740 [-14.334, -1.421]   (E145 R-T1b: CUSUM is worse than own's raw surprise)")]
    for name, a, b, reg in rows:
        # report in the registry's orientation "T(first) - T(second)" as in E145: own - X etc.
        d = (P("ck2", a, s) - P("ck2", b, s))
        c = ST.summ(d.mean(), ST.pair_bootstrap({"d": d}, boot, np.random.default_rng(7))[1]["d"] / len(d))
        print("   T(%s) - T(%s) = %s     registered: %s" % (a, b, fmt(c), reg))
    # information split own vs mw, own vs pf32, own vs cusum
    for x in ("mw", "pf32", "cusum"):
        To, Tso, Tx, Tsx = P("ck2", "own", s), P("ck2", "shuf_own", s), P("ck2", x, s), P("ck2", "shuf_" + x, s)
        d = H.split(To, Tso, Tx, Tsx)
        v = {"T6": To - Tx, "dI": (To - Tso) - (Tx - Tsx), "dJ": Tso - Tsx}
        ci = {k: ST.summ(a.mean(), ST.pair_bootstrap({"d": a}, boot, np.random.default_rng(11))[1]["d"] / len(a)) for k, a in v.items()}
        print("   split own vs %-5s T = %s  dI = %s  dJ = %s" % (x, fmt(ci["T6"]), fmt(ci["dI"]), fmt(ci["dJ"])))
    print("   registered splits (own - X): PF-32  T -87.50, dI -74.2 [-82.7, -65.8], dJ -13.3 ; MW  T -108.02, dI -101.25 [-109.90, -92.60], dJ -6.77 [-13.12, -0.45]")
    s = S_K_CK1
    d = P("ck1", "own_ck1", s) - P("ck1", "pf32_ck1", s)
    c = ST.summ(d.mean(), ST.pair_bootstrap({"d": d}, boot, np.random.default_rng(13))[1]["d"] / len(d))
    print("E. hopper-hop ck1, block 101200-101999 (n = 800), s_k = %.4f: T(own) - T(PF-32 refitted) = %s     registered: -8.93 [-12.46, -5.38]  (E145 C-PF)" % (s, fmt(c)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=20000)
    a = ap.parse_args()
    cells = load_cells()
    table_ab(cells)
    table_c(cells)
    table_de(a.boot)


if __name__ == "__main__":
    main()
