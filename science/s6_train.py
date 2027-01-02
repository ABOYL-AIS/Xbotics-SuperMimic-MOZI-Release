"""S6 training-only changes. Both controllers export the stock observation ABI."""
from dataclasses import replace
from functools import wraps

import numpy as np
import torch

from s6_plan import mx_steps


class Response(torch.nn.Module):
    """Residual of normalized requested position and sensed position per history tick."""
    def __init__(self, original):
        super().__init__()
        self.original = original

    def update(self, values):
        self.original.update(values)

    def forward(self, values):
        h = self.original(values)
        action = h[..., 44:63]
        mismatch = torch.tanh(action - h[..., 6:25])
        return torch.cat((h[..., :44], action + 0.25 * mismatch), dim=-1)


def strengthen(r):
    rep = r._representation
    if rep.proprio_term_widths(19) != [3, 3, 19, 19, 19]:
        raise ValueError("unrecognized observation layout")
    rep.reward_cfg = replace(rep.reward_cfg, foot_slip_weight=0.60)
    actor = r.policy_learner.actor
    actor.obs_normalizer = Response(actor.obs_normalizer)
    print("S6 normalized response residual 0.25; slip penalty", rep.reward_cfg.foot_slip_weight)


def mild(sample):
    @wraps(sample)
    def apply(env, env_ids, asset_cfg, **params):
        import mujoco
        sample(env, env_ids, asset_cfg, **params)
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        soles = env.scene[asset_cfg.name].indexing.geom_ids[asset_cfg.geom_ids]
        plane, = np.flatnonzero(env.sim.mj_model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        fr = env.sim.model.geom_friction
        original = fr[ids, soles[0], 0]
        mu = torch.where(torch.rand_like(original) < 0.15,
                         0.12 + 0.28 * torch.rand_like(original), original)
        fr[ids[:, None], soles[None, :], 0] = mu[:, None]
        fr[ids, int(plane), 0] = mu
    return apply


class Alternating:
    """Same rollout and replay buffer, alternate integration every 128 policy ticks."""
    def __init__(self, env, start):
        from s5_native import Native
        self.sim = sim = env.sim
        self.bam = bam = env.scene["robot"].actuators[0]
        self.mj = sim.step, sim.forward, bam._dof_friction_force
        self.native = Native(env)
        self.mx = sim.step, sim.forward, bam._dof_friction_force
        self.start = start
        self.use_mx = True
        self.switch(start)

    def switch(self, tick):
        mx = tick % 256 >= 128
        if mx != self.use_mx:
            self.sim.step, self.sim.forward, self.bam._dof_friction_force = self.mx if mx else self.mj
            if not mx:
                self.sim.data.qacc_warmstart.zero_()
            self.sim.forward()
            self.use_mx = mx

    def check(self, step):
        if self.native.calls != 5 * (mx_steps(step) - mx_steps(self.start)):
            raise RuntimeError("native substep count mismatch")
