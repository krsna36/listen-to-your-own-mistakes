#!/usr/bin/env python
"""Fit the persistence map M and its top-32 subspace V from a signal-free collection (the recipe of E139-R / E145), on the CPU.

    python scripts/fit_from_collection.py --ckpt hopper-hop-2.pt --collect collection.jsonl --train 56000 56150 --out out_dir

The collection is a jsonl of K3-clock episodes, one record per episode, with the fields  ep, obs (501 x 15), act (500 x 4), plan_t.
The registered fit used E123's 200 episodes 56000-56199 on hopper-hop checkpoint 2 and the train split 56000-56149 (49,800 pairs):
the released V (data/matrices/pf32_V.npy) is the top-32 right singular subspace of that fit; run with the registered environment
(torch 2.14.0, numpy 2.5.3) it is reproduced bit for bit, other environments agree to about 1e-6 (the subspace, not the basis, is what matters).

The data/fixtures/e145_log0_r_3ep.jsonl fixture (3 episodes) is the same format; fitting it is a smoke test, not the registered matrix.
"""
import argparse
import hashlib
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from bpwa import fit as F        # noqa: E402
from bpwa import signals as S    # noqa: E402
from bpwa.adapters.tdmpc2 import load_latent_model   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("BPWA_TDMPC2_CKPT"))
    ap.add_argument("--collect", required=True)
    ap.add_argument("--train", nargs=2, type=int, default=None, metavar=("LO", "HI"), help="episode ids [LO, HI) used for the fit (default: all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--m", type=int, default=32)
    a = ap.parse_args()
    lat = load_latent_model(a.ckpt)
    E_all, plans = [], []
    for line in open(a.collect):
        r = json.loads(line)
        if a.train and not (a.train[0] <= r["ep"] < a.train[1]):
            continue
        obs, act = np.array(r["obs"], np.float32), np.array(r["act"], np.float32)
        Z = lat.encode(obs)
        E_all.append(S.rollout_errors(lat.next, Z, act, r["plan_t"], max_age=3, batched=True))
        plans.append(r["plan_t"])
    out = F.fit_persistence(E_all, plans, m=a.m)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "pf_M.npy"), out["M"])
    np.save(os.path.join(a.out, "pf32_V.npy"), out["V"])
    b = io.BytesIO(); np.save(b, np.ascontiguousarray(out["V"]))
    print("episodes %d, pairs %d, svd route %s; S[0:6] %s; S[m-1] %.4f S[m] %.4f; np.save sha256 of V %s" % (
        len(E_all), out["n_pairs"], out["route"], [round(float(x), 4) for x in out["S"][:6]], out["S"][a.m - 1], out["S"][a.m], hashlib.sha256(b.getvalue()).hexdigest()))


if __name__ == "__main__":
    main()
