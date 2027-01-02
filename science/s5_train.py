"""Second-stage warm start, anchored BPTT and reset-time curriculum."""
import copy
from functools import wraps

import numpy as np
import torch
from s5_plan import course, parent, SIGMA, KL_WEIGHT


def curriculum(sample):
    @wraps(sample)
    def change(env, env_ids, asset_cfg, **params):
        import mujoco

        sample(env, env_ids, asset_cfg, **params)
        prob, low, high, _ = course(getattr(env, "s5_step", 0))
        ids = (torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids)
        soles = env.scene[asset_cfg.name].indexing.geom_ids[asset_cfg.geom_ids]
        plane, = np.flatnonzero(env.sim.mj_model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        friction = env.sim.model.geom_friction
        original = friction[ids, soles[0], 0]
        mu = torch.where(torch.rand_like(original) < prob,
                         low + (high - low) * torch.rand_like(original), original)
        friction[ids[:, None], soles[None, :], 0] = mu[:, None]
        friction[ids, int(plane), 0] = mu
    return change


def warm_start(r, state, models, root, digest):
    seed = state["id"][1]
    receipt = parent(seed)
    src = root / "jobs" / f"sm-{seed}"
    proof = receipt["done"]
    for name in ("latest.pt", "policy.onnx", "train.jsonl", "git_commit.txt"):
        if digest(src / name) != proof[name]:
            raise ValueError(f"parent digest mismatch: {name}")
    base = torch.load(src / "latest.pt", map_location="cpu", mmap=True, weights_only=False)
    if (base["id"] != ("sm", seed, receipt["train_commit"], state["id"][3])
            or base["step"] != 24576 or state["step"] and
            state["extra"]["parent"] != proof["latest.pt"]):
        raise ValueError("unmatched S2 endpoint")
    for m, weights in zip(models, base["models"], strict=True):
        m.load_state_dict(weights)
    learner = r.policy_learner
    learner.s5_anchor = copy.deepcopy(learner.actor).eval().requires_grad_(False)
    learner.s5_kl = torch.zeros((), device=r.device)
    learner.s5_sigma, learner.s5_weight = SIGMA, KL_WEIGHT
    r._warmup_excite_steps = 0
    print("verified S2 parent", seed, proof, flush=True)
    return proof["latest.pt"]


def progress(r, step):
    env = r.env.unwrapped
    env.s5_step = step
    delay = env.scene["robot"].actuators[0]._delay_buffer
    delay._jitter_max = course(step)[3]
