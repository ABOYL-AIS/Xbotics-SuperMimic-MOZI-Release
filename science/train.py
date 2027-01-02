"""Matched simulation budgets for differentiable SuperMimic and model-free PPO."""

import hashlib
import json
import os
import random
import sys
import time
from dataclasses import replace
from functools import wraps
from pathlib import Path

import numpy as np
import torch
from rl.tasks.supermimic import robot
from rl.tasks.supermimic.configs.train_cfg import get_recipe
from rl.tasks.supermimic.models import build_mlp
from rl.tasks.supermimic.runners.supermimic_runner import (
    Ratio,
    SuperMimicRunner,
    SuperMimicRunnerCfg,
    export_actor_as_onnx,
    sample_start,
)
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/sci-bench"
N, STEPS, INTERVAL = 2048, 24576, 2048
TRAIN = ROOT
LOCK = HERE / "locks/train.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_train():
    p = LOCK
    rows = json.loads(p.read_text())
    train = TRAIN / "train"
    ua = TRAIN != ROOT
    if (
        len(rows) != (49 if ua else 64)
        or digest(p) != digest(TRAIN / "train.json")
        or set(train.iterdir()) != {TRAIN / r["file"] for r in rows}
    ):
        raise ValueError("unexpected training set")
    for r in rows:
        path = TRAIN / r["file"]
        if (
            (r["category"] in ("dance", "obstacles", "jumps") if ua
             else r["subject"] not in range(1, 5))
            or path.resolve() != ROOT / r.get("source", r["file"])
            or digest(path) != r["npz"]
        ):
            raise ValueError("contamination or invalid NPZ")


def recipe(arm):
    rec = get_recipe("gencoord-moziv1")
    if arm == "curr-sm":
        return replace(rec, actuator=replace(rec.actuator, delay_min_lag=4,
                       delay_max_lag=8, delay_nominal_prob=1., delay_step_jitter_max=2),
                       algo=replace(rec.algo, action_history_len=rec.action_history_len))
    if arm == "short":
        return replace(rec, algo=replace(rec.algo, policy_horizon=8))
    if arm != "dr":
        return rec
    phys = rec.randomization.physics
    foot = replace(
        phys.foot_friction, bimodal_range=(0.10, 1.80),
        peak1_mean=0.22, peak1_std=0.08, peak1_clamp=(0.10, 0.40), peak1_prob=0.35,
        peak2_mean=1.0, peak2_std=0.2, peak2_clamp=(0.55, 1.60), peak2_prob=0.40,
    )
    phys = replace(
        phys, foot_friction=foot, body_mass_scale_range=(0.85, 1.25),
        push_interval_s=(1.0, 2.5), push_vel_xy_m_s=0.22,
    )
    return replace(
        rec, randomization=replace(rec.randomization, physics=phys),
        actuator=replace(rec.actuator, delay_min_lag=4, delay_max_lag=8,
                         delay_step_jitter_max=2),
        algo=replace(rec.algo, action_history_len=rec.action_history_len),
    )


def match_ground(sample):
    # MuJoCo can take the larger sliding coefficient at a contact.
    import mujoco

    @wraps(sample)
    def apply(env, env_ids, asset_cfg, **params):
        sample(env, env_ids, asset_cfg, **params)
        (plane,) = np.flatnonzero(
            env.sim.mj_model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        )
        sole = env.scene[asset_cfg.name].indexing.geom_ids[asset_cfg.geom_ids][0]
        ids = slice(None) if env_ids is None else env_ids
        friction = env.sim.model.geom_friction
        friction[ids, int(plane), 0] = friction[ids, sole, 0]

    return apply


def environment(seed, folder, arm="sm"):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from rl.tasks.supermimic.tasks.env_cfgs import gencoord_env_cfg

    rec = recipe(arm)
    cfg = gencoord_env_cfg(
        TRAIN / "train", num_envs=N, recipe=rec, randomize=True, play=False, cyclic=True
    )
    cfg.seed = seed
    if arm == "dr":
        term = cfg.events["foot_friction"]
        term.func = match_ground(term.func)
    if arm == "curr-sm":
        from s5_train import curriculum
        term = cfg.events["foot_friction"]
        term.func = curriculum(term.func)
    if arm == "slip-sm":
        from s6_train import mild
        term = cfg.events["foot_friction"]
        term.func = mild(term.func)
    if arm in ("rev-sm", "dual-sm"):
        cfg.events["foot_solref"].params["nominal_prob"] = 1.0
    print("arm", arm, rec)
    if not {"foot_friction", "body_mass", "base_com", "bam_friction"} <= set(
        cfg.events
    ):
        raise ValueError("incomplete DR")
    print("DR", list(cfg.events))
    conf = SuperMimicRunnerCfg.from_recipe(
        rec, max_iterations=STEPS, run_dir=str(folder)
    )
    if arm == "curr-sm":
        from s5_plan import LR
        conf.policy = replace(conf.policy, lr=LR)
    conf.use_wandb = False
    conf.buffer_size = 128
    conf.wm.batch_size = conf.policy.batch_size = N
    conf.wm.num_batches = 10
    conf.replay_ratio = 24
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    env.sim.expand_model_fields(
        (
            "dof_frictionloss",
            "dof_damping",
            "geom_friction",
            "geom_solref",
            "body_inertia",
        )
    )
    wrapped = RslRlVecEnvWrapper(env, clip_actions=robot.ACTION_CLIP)
    return SuperMimicRunner(wrapped, conf, log_dir=folder, device="cuda:0")


def observation(r):
    obs = r.env.get_observations()
    state = obs["full_state"]
    return r._build_sim_obs_td(
        r._representation.represent(state),
        r._representation.extract_aux_state(state),
        obs["actor"],
        r.motion_cmd.time_steps,
        r._sim_context.read(r.env.unwrapped),
    )


class PPO:
    """On-policy clipped Gaussian PPO. No learned dynamics or imagined transitions."""

    def __init__(self, actor, device, lr=2e-4, sigma=0.25):
        self.actor = actor
        self.critic = build_mlp(946, (768, 768), 1).to(device)
        self.params = list(actor.parameters()) + list(self.critic.parameters())
        self.opt = torch.optim.Adam(self.params, lr=lr)
        self.sigma = sigma
        self.anchor = None

    def value(self, td):
        x = torch.cat(
            (
                self.actor.obs_normalizer(td["history"]).flatten(1),
                self.actor.goal_normalizers["motion"](td["goal_motion"]),
            ),
            dim=-1,
        )
        return self.critic(x).squeeze(-1)

    def dist(self, td):
        return torch.distributions.Normal(self.actor(td).clamp(-3, 3), self.sigma)

    @torch.no_grad()
    def rollout(self, r):
        batch = []
        for _ in range(32):
            td = observation(r).clone()
            d = self.dist(td)
            a = d.sample()
            times = r.motion_cmd.time_steps.clone()
            new, reward, done, _ = r.env.step(a.clamp(-3, 3))
            r._advance_sim_history(new["actor"], a.clamp(-3, 3), done)
            if r._sampler is not None:
                manager = r.env.unwrapped.termination_manager
                trunc = manager.time_outs.bool()
                end = r.motion_cmd.at_clip_end
                weights = r._sampler.record(
                    times, reward, manager.terminated.bool() & ~trunc, end, trunc & ~end
                )
                if weights is not None:
                    r.motion_cmd.set_sampling_distribution(weights)
            batch.append(
                (
                    td,
                    a,
                    d.log_prob(a).sum(-1),
                    self.value(td),
                    reward.clone(),
                    done.bool().clone(),
                )
            )
        return batch, self.value(observation(r))

    def update(self, batch, last, normalize=True):
        td, act, old, val, reward, done = [
            torch.stack(v) for v in zip(*batch, strict=True)
        ]
        adv = torch.zeros_like(val)
        gae = 0.0
        for t in reversed(range(len(batch))):
            mask = (~done[t]).float()
            gae = reward[t] - val[t] + 0.99 * mask * (last + 0.95 * gae)
            adv[t] = gae
            last = val[t]
        target = (adv + val).flatten()
        adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).flatten()
        td = td.reshape(-1)
        act, old = act.flatten(0, 1), old.flatten()
        for _ in range(4):
            for i in torch.randperm(len(old), device=old.device).split(4096):
                mini = td[i]
                dist = self.dist(mini)
                ratio = (dist.log_prob(act[i]).sum(-1) - old[i]).exp()
                gain = torch.minimum(ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i])
                loss = (
                    -gain.mean() + 0.5 * (self.value(mini) - target[i]).square().mean()
                )
                if self.anchor is not None:
                    with torch.no_grad():
                        mu = self.anchor(mini).clamp(-3, 3)
                    # Exact joint KL for equal fixed diagonal covariances.
                    kl = 0.5 * ((dist.mean - mu) / self.sigma).square().sum(-1).mean()
                    loss = loss + 0.05 * kl
                    self.last_kl = kl.detach()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
                self.opt.step()
        if normalize:
            with torch.no_grad():
                self.actor.update_normalization(td)


def journal(arm, seed, revision):
    identity = (arm, seed, revision, digest(LOCK))
    path = Path("latest.pt")
    state = (
        torch.load(path, map_location="cpu", weights_only=False)
        if path.exists()
        else {"id": identity, "step": 0, "wall": 0.0}
    )
    if state["id"] != identity:
        raise ValueError("wrong resume identity")
    return state


def checkpoint(state, step, seconds, models, opts, extra):
    torch.cuda.synchronize()
    obj = {
        "id": state["id"],
        "step": step,
        "wall": seconds,
        "extra": extra,
        "models": [m.state_dict() for m in models],
        "opts": [o.state_dict() for o in opts],
        "cpu": torch.get_rng_state(),
        "gpu": torch.cuda.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    tmp = Path("latest.next")
    torch.save(obj, tmp)
    proof = torch.load(tmp, map_location="cpu", mmap=True, weights_only=False)
    if proof["step"] != step or proof["id"] != state["id"]:
        raise ValueError("checkpoint readback")
    tmp.replace("latest.pt")
    req = Path("checkpoint.request")
    if req.exists():
        import shutil

        target = Path(req.read_text().strip())
        if target.is_absolute() and target.is_relative_to(ROOT) and not target.exists():
            shutil.copyfile("latest.pt", target)
            req.replace("checkpoint.served")


def restore(state, models, opts):
    if state["step"]:
        for m, s in zip(models, state.pop("models"), strict=True):
            m.load_state_dict(s)
        for o, s in zip(opts, state.pop("opts"), strict=True):
            o.load_state_dict(s)
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        np.random.set_state(state["numpy"])
        random.setstate(state["python"])


def fit(r, arm, state):
    learner = r.policy_learner
    actor = learner.actor
    sm = arm in ("slip-sm", "dual-sm", "curr-sm", "rev-sm", "sm", "dr", "short", "ua-sm", "scale-sm")
    ppo = None if sm else PPO(actor, r.device)
    models = (
        [actor, learner.critic, r._dynamics, r._sim_context]
        if sm
        else [actor, ppo.critic]
    )
    opts = (
        [
            *learner.actor_optimizers,
            *learner.critic_optimizers,
            *r.world_model_learner.optimizers,
        ]
        if sm
        else [ppo.opt]
    )
    parent = None
    if arm == "curr-sm":
        from s5_train import progress, warm_start
        parent = warm_start(r, state, models, ROOT, digest)
        progress(r, state["step"] % STEPS)
    if arm == "rev-sm":
        from s5_native import Native
        native = Native(r.env.unwrapped)
    if arm == "slip-sm":
        from s6_train import strengthen
        strengthen(r)
    if arm == "dual-sm":
        from s6_train import Alternating
        from s6_plan import mx_steps
        mixed = Alternating(r.env.unwrapped, state["step"])
    restore(state, models, opts)
    def milestone(step):
        if arm.startswith("scale-") and step in (6144, 12288, 24576, 49152) and step < STEPS:
            dest = Path("nodes") / str(step * N)
            # Checkpoint is durable before export. Re-export a torn node on resume.
            with torch.random.fork_rng(devices=[0]):
                export(r, actor, dest)

    milestone(state["step"])
    cfg = r.cfg
    ratio = Ratio(
        N / cfg.wm.num_batches / cfg.wm.batch_size / cfg.wm.horizon * cfg.replay_ratio
    )
    buf = r.replay_buffer
    if state["step"]:
        extra = state.pop("extra")
        r._collection_steps = state["step"]
        if sm:
            ratio._prev = extra["prev"]
            buf._step, buf.num_transitions = extra["cursor"]
            buf._storage.load_state_dict(extra["replay"])
            # A resumed process starts new episodes. Never learn across this seam.
            buf._storage["truncated"][:, (buf._step - 1) % buf.buffer_size] = True
        if r._sampler is not None:
            for k, v in extra["sampler"].items():
                setattr(r._sampler, k, v.to(r.device) if torch.is_tensor(v) else v)
            r.motion_cmd.set_sampling_distribution(extra["probs"].to(r.device))
        del extra
    r.env.reset()
    r._seed_sim_history()
    start = time.monotonic()
    stats = torch.zeros(4, device=r.device)
    # Training-only diagnostics at each pre-action observation. Episode failures are
    # logged separately from the full-clip, paired L4 endpoint evaluation.
    orig = r.env.step

    @torch.no_grad()
    def measured(a):
        cmd = r.motion_cmd
        delta = cmd.robot_body_pos_w - cmd.body_pos_w
        stats[0].add_((delta - delta[:, :1]).norm(dim=-1).mean() * 1000)
        out = orig(a)
        stats[1].add_(r.env.unwrapped.termination_manager.terminated.float().sum())
        stats[2].add_(out[2].bool().float().sum())
        stats[3].add_(1)
        return out

    r.env.step = measured
    stride = 1 if sm else 32
    for i in range(state["step"], STEPS, stride):
        if sm:
            if arm == "curr-sm":
                progress(r, i)
            if arm == "dual-sm":
                mixed.switch(i)
            r.step()
            for _ in range(ratio(i)):
                if buf.num_transitions >= cfg.wm.horizon:
                    r.world_model_learner.update(
                        buf.sample(cfg.wm.horizon, cfg.wm.batch_size)
                        for _ in range(cfg.wm.num_batches)
                    )
                    learner.update(
                        sample_start(
                            buf,
                            cfg.history_length,
                            cfg.policy.batch_size,
                            action_history_len=cfg.action_history_len,
                        )
                        for _ in range(cfg.policy.num_batches)
                    )
        else:
            ppo.update(*ppo.rollout(r))
        step = i + stride
        if step % 128 == 0:
            dist, failed, ends, count = stats.tolist()
            row = {
                "step": step,
                "transitions": step * N,
                "seconds": state["wall"] + time.monotonic() - start,
                "train_mpjpe_mm": dist / count,
                "train_failure_rate": failed / ends if ends else None,
                "episode_ends": ends,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
            if arm == "curr-sm":
                from s5_plan import course
                row.update(parent=parent, curriculum=course(i), kl_first=learner.s5_kl.item())
            if arm in ("slip-sm", "dual-sm"):
                mx = 0
                if arm == "dual-sm":
                    mixed.check(step)
                    mx = mx_steps(step)
                row.update(parent=None, mj_transitions=(step-mx)*N,
                           mx_transitions=mx*N, mx_substeps=mx*N*5)
            if arm == "rev-sm":
                if native.calls != 5 * (step - state["step"]):
                    raise RuntimeError("unexpected native integration count")
                row.update(parent=None, mx_substeps=step * N * 5)
            with open("train.jsonl", "a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
            print(row, flush=True)
            stats.zero_()
        if step % INTERVAL == 0 or Path("checkpoint.request").exists():
            extra = {"parent": parent} if parent else {}
            if sm:
                extra.update(
                    prev=ratio._prev,
                    cursor=(buf._step, buf.num_transitions),
                    replay=buf._storage.state_dict(),
                )
            if r._sampler is not None:
                extra.update(
                    sampler={
                        k: v
                        for k, v in vars(r._sampler).items()
                        if torch.is_tensor(v) or k == "_step"
                    },
                    probs=r.motion_cmd._external_probs,
                )
            checkpoint(
                state,
                step,
                state["wall"] + time.monotonic() - start,
                models,
                opts,
                extra,
            )
            milestone(step)
    export(r, actor, Path.cwd())


def export(r, actor, dest):
    export_actor_as_onnx(
        actor=actor,
        env=r.env.unwrapped,
        path=dest,
        run_name=Path.cwd().name,
        term_widths=r._representation.proprio_term_widths(r._num_actions),
        anchor_ori_yaw_align="none",
        joint_vel_source="encoder_fd",
    )


def main(arm, seed, revision):
    global TRAIN, LOCK, STEPS, INTERVAL
    if arm in ("slip-sm", "dual-sm"):
        import s6_plan
        if digest(LOCK) != s6_plan.TRAIN or (N, STEPS) != (2048, 24576):
            raise ValueError("S6 budget or train lock")
        INTERVAL = 1024
    if arm in ("curr-sm", "rev-sm"):
        import s5_plan
        if digest(LOCK) != s5_plan.TRAIN or N != s5_plan.BATCH:
            raise ValueError("s5 train lock")
        STEPS = s5_plan.STEPS[arm]
        INTERVAL = 512 if arm == "curr-sm" else 1024
    if arm.startswith("ua-"):
        TRAIN = ROOT / "s4/ua"
        LOCK = HERE / "s4locks/train.json"
    if arm == "scale-ppo":
        STEPS = 98304
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    check_train()
    state = journal(arm, seed, revision)
    if arm in ("mx", "kl", "native"):
        from target import adapt

        return adapt(seed, state)
    runner = environment(seed, Path.cwd(), arm)
    try:
        fit(runner, arm, state)
    finally:
        runner.logger.close()
        runner.env.unwrapped.close()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
