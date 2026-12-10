import json
import os
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@pytest.fixture(scope="session")
def data_dir():
    return DATA


@pytest.fixture(scope="session")
def log0_episodes():
    """The first three episodes of the E145 Stage-0 log (hopper-hop ck2, K3 clock, push-free): observations, actions, plan ticks and the logged signals."""
    with open(DATA / "fixtures" / "e145_log0_r_3ep.jsonl") as f:
        return [json.loads(l) for l in f]


@pytest.fixture(scope="session")
def latent_model():
    ckpt = os.environ.get("BPWA_TDMPC2_CKPT")
    if not ckpt or not os.path.isfile(ckpt):
        pytest.skip("BPWA_TDMPC2_CKPT not set: the stored-record tests need the released hopper-hop checkpoint 2")
    from bpwa.adapters.tdmpc2 import load_latent_model
    return load_latent_model(ckpt)
