"""TD-MPC2 (Hansen, Su, Wang; https://github.com/nicklashansen/tdmpc2).

What the alarms need from a world model: (1) an encoder  z = enc(obs)  and (2) a one-step latent dynamics  z' = f(z, a).
TD-MPC2's learned model has both (``agent.model.encode(obs, task)`` and ``agent.model.next(z, a, task)``); its MPPI planner
returns the first ``HC`` actions of the best plan, and the planner's own predicted latents along them are the
``preds`` the alarm compares against.

Two things are provided here.

1. :class:`LatentModel` + :func:`load_latent_model`: a CPU, numpy-callable re-implementation of the 5M-parameter state-based
   encoder and dynamics, loaded from the RELEASED TD-MPC2 checkpoint (``<task>-<n>.pt`` of the upstream project).  This is what
   the stored-record tests use: it reproduces the logged PF / MW signals from stored observations and actions without a GPU or
   the upstream package.  Its layers (Linear -> LayerNorm -> Mish, the last layer SimNorm(8)) follow the upstream
   ``common/layers.py`` ``NormedLinear``.  Provenance: analysis/e139_review_work/lat.py (the research code's own re-implementation).

2. :class:`UpstreamPlanner`: the few lines that adapt an upstream ``TDMPC2`` agent to the executor's Planner interface.
   It is a sketch of the connection, kept short on purpose; the frozen experiment loop (experiments/tdmpc2/e103_run.py) wraps the
   same objects with the project's cached-plan planner ``plan_full`` (which ran 3 MPPI iterations per plan).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

OBS_DIM, LATENT_DIM, ACT_DIM_HOPPER = 15, 512, 4     # hopper-hop: 15-D state, 512-D latent (8 x SimNorm groups of 64), 4-D action


class LatentModel:
    """encode(obs) -> z and next(z, a) -> z' as float64 numpy callables over the released checkpoint's weights."""

    def __init__(self, enc, dyn):
        self._enc, self._dyn = enc, dyn

    def encode(self, obs):
        """Encoder latent(s): obs (15,) or (N, 15) -> (512,) or (N, 512), float64."""
        import torch
        with torch.no_grad():
            return self._enc(torch.as_tensor(np.asarray(obs, dtype=np.float32))).double().numpy()

    def next(self, z, a):
        """The planner's own one-step latent dynamics, for one latent (512,) / action (4,) or a batch (P, 512) / (P, 4).  Computed in float32 (the network's), returned as float64."""
        import torch
        with torch.no_grad():
            x = torch.cat([torch.as_tensor(np.asarray(z, dtype=np.float32)), torch.as_tensor(np.asarray(a, dtype=np.float32))], dim=-1)
            return self._dyn(x).double().numpy()


def load_latent_model(ckpt_path: Optional[str] = None) -> LatentModel:
    """Build the CPU latent model from a released TD-MPC2 hopper-hop checkpoint (5M, state-based).

    ckpt_path defaults to $BPWA_TDMPC2_CKPT.  The checkpoint is NOT redistributed here; download it from the upstream project.
    Provenance: analysis/e139_review_work/lat.py::build / NL.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ckpt_path = ckpt_path or os.environ.get("BPWA_TDMPC2_CKPT")
    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError("set BPWA_TDMPC2_CKPT to a released TD-MPC2 hopper-hop checkpoint (see docs/reproduce.md)")

    class NL(nn.Module):
        """TD-MPC2's NormedLinear: Linear -> LayerNorm -> act (Mish, or SimNorm(8) on the last layer)."""

        def __init__(self, i, o, simnorm=False):
            super().__init__()
            self.lin, self.ln, self.simnorm = nn.Linear(i, o), nn.LayerNorm(o), simnorm

        def forward(self, x):
            x = self.ln(self.lin(x))
            if self.simnorm:
                s = x.shape
                return F.softmax(x.view(*s[:-1], -1, 8), dim=-1).view(*s)
            return F.mish(x)

    torch.set_num_threads(2)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
    obs_dim = int(sd["_encoder.state.0.weight"].shape[1])
    enc_hid = int(sd["_encoder.state.0.weight"].shape[0])
    lat_dim = int(sd["_encoder.state.1.weight"].shape[0])
    dyn_hid = int(sd["_dynamics.0.weight"].shape[0])
    act_dim = int(sd["_dynamics.0.weight"].shape[1]) - lat_dim
    enc = nn.Sequential(NL(obs_dim, enc_hid), NL(enc_hid, lat_dim, True))
    dyn = nn.Sequential(NL(lat_dim + act_dim, dyn_hid), NL(dyn_hid, dyn_hid), NL(dyn_hid, lat_dim, True))
    for net, pre, n in ((enc, "_encoder.state.", 2), (dyn, "_dynamics.", 3)):
        for i in range(n):
            m = net[i]
            m.lin.weight.data.copy_(sd[pre + "%d.weight" % i])
            m.lin.bias.data.copy_(sd[pre + "%d.bias" % i])
            m.ln.weight.data.copy_(sd[pre + "%d.ln.weight" % i])
            m.ln.bias.data.copy_(sd[pre + "%d.ln.bias" % i])
    enc.eval()
    dyn.eval()
    return LatentModel(enc, dyn)


class UpstreamPlanner:
    """Adapt an upstream ``tdmpc2.TDMPC2`` agent to :class:`bpwa.executor.Planner` (a sketch).

    ``plan_fn(agent, obs, first, prev, shift) -> (actions, prev, preds)`` is the cached-plan planner: the upstream MPPI ``plan`` modified
    to return the first ``HC`` actions and the latents predicted along them (the project's ``gate2_cached.plan_full`` does this).
    The alarm needs nothing else: ``encode`` and ``plan`` below.
    """

    def __init__(self, agent, plan_fn):
        self.agent, self.plan_fn = agent, plan_fn

    def encode(self, obs):
        import torch
        with torch.no_grad():
            return self.agent.model.encode(torch.as_tensor(obs).float().to(self.agent.device).unsqueeze(0), None)[0].double().cpu().numpy()

    def plan(self, obs, first, prev, shift):
        actions, prev, preds = self.plan_fn(self.agent, obs, first, prev, shift)
        return actions.detach().cpu().numpy(), prev, preds.detach().double().cpu().numpy()
