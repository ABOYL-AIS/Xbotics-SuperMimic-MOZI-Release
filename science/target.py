"""Native MotrixSim PPO fine tuning of a same-seed completed SuperMimic policy."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from rl.tasks.supermimic.models import MultiEncoderAE
from rl.tasks.supermimic.representations import term_major_to_temporal
from rl.tasks.supermimic.runners.exporter import export_actor_standalone
from tensordict import TensorDict
from tools.sim2sim import SuperMimicOnnxBundle
from train import PPO, ROOT, STEPS, checkpoint, digest, restore

sys.path.append(os.environ["MTX_SITE"])
import motrixsim
from e1_player import XYPlayer, contract
from stage2_backend import SOLES, MotrixStepper, compile_scene, robot

BATCH = 8
LENGTH = 64
UPDATES = 256


def actor_from(weights, device):
    actor = MultiEncoderAE(
        63,
        19,
        [SimpleNamespace(name="motion", goal_dim=442)],
        {"motion": 1.0},
        64,
        (768, 768),
        1.0,
        8,
        history_encoder_dim=192,
        sim_ctx_dim=51,
        priv_aux_weight=0.05,
    )
    if weights is not None:
        actor.load_state_dict(weights)
    return actor.to(device)


def as_td(flat, device):
    x = torch.as_tensor(flat, dtype=torch.float32, device=device)
    return TensorDict(
        {
            "history": term_major_to_temporal(x[:, :504], [3, 3, 19, 19, 19], 8),
            "goal_motion": x[:, 504:],
        },
        batch_size=[len(x)],
    )


def reset(sim, scene, anchored):
    sim._mujoco = mujoco
    sim.reset(frame=np.random.randint(sim.bundle.num_frames - LENGTH - 1))
    mx = MotrixStepper(sim, scene)
    if anchored:
        from action_lag import Lag

        sim.delay_queue = Lag([sim.data.qpos[sim.tree_qids].copy()] * 9, maxlen=9)
        if np.random.rand() < 0.35:
            mu = np.random.uniform(0.10, 0.40)
            for name in ("floor", *SOLES):
                friction = sim.model.geom(name).friction.astype(np.float32)
                friction[0] = mu
                geom = mx.model.get_geom(name)
                geom.set_friction_override(mx.data, friction)
                np.testing.assert_allclose(
                    geom.get_friction_override(mx.data)[0], friction, rtol=1e-5
                )


@torch.no_grad()
def collect(ppo, sims, scene, device):
    batch = []
    anchored = ppo.anchor is not None
    for sim in sims:
        reset(sim, scene, anchored)
    for step in range(LENGTH):
        td = as_td(np.stack([s._build_obs() for s in sims]), device)
        dist = ppo.dist(td)
        actions = dist.sample()
        rewards = []
        done = []
        for s, a in zip(sims, actions.cpu().numpy(), strict=True):
            # The native stepper integrates all five substeps. Preserve the frozen
            # observation, named servo, and delay paths when injecting PPO samples.
            s.bundle.act = lambda obs, t, sample=a: sample
            if anchored:
                s.delay_queue.lag = np.random.randint(4, 9)
            t = s.step()["frame"] + 1
            ref = s.bundle.motion
            joint = s.data.qpos[s.tree_qids] - ref["joint_pos"][t]
            dx = s.data.qpos[:3] - ref["body_pos_w"][t, 0]
            upright = 1 - 2 * np.sum(s.data.qpos[4:6] ** 2)
            fail = abs(dx[2]) > 0.25 or 1 - upright > 0.8
            rewards.append(
                np.exp(-np.mean(joint**2) / 0.04)
                + np.exp(-np.sum(dx**2) / 0.0121)
                - float(fail)
            )
            done.append(fail or step == LENGTH - 1)
            if fail and step + 1 < LENGTH:
                reset(s, scene, anchored)
        batch.append(
            (
                td,
                actions,
                dist.log_prob(actions).sum(-1),
                ppo.value(td),
                torch.tensor(rewards, dtype=torch.float32, device=device),
                torch.tensor(done, device=device),
            )
        )
    return batch, torch.zeros(len(sims), device=device)


def scratch(actor, dst, train_hash):
    # A random deployment bundle supplies only observation/servo metadata.
    # No source simulator policies, learned normalizers or replay are loaded.
    rows = json.loads((ROOT / "train.json").read_text())
    motion = SimpleNamespace(sha256=train_hash, cyclic=True,
                             time_step_total=sum(r["steps"] + 1 for r in rows))
    export_actor_standalone(
        actor=actor, motion=motion, path=dst, run_name="scratch",
        term_widths=[3, 3, 19, 19, 19], include_motion_buffers=False,
        kp_fw_legs=16., kp_fw_others=10.,
        kp_fw_per_joint=(8, 10, 10, 10, 14, 20, 16, 16, 14, 14,
                         10, 10, 10, 14, 20, 16, 16, 14, 14),
        delay_min_lag=4, delay_max_lag=12, delay_nominal_lag=6,
        anchor_ori_yaw_align="none", joint_vel_source="encoder_fd",
    )


def source(seed, state):
    src = ROOT / "jobs" / f"sm-{seed}"
    subprocess.run(["sha256sum", "-c", "done.sha256"], cwd=src, check=True)
    start_policy = digest(src / "policy.onnx")
    base = torch.load(
        src / "latest.pt", map_location="cpu", mmap=True, weights_only=False
    )
    if (
        base["id"][:2] != ("sm", seed)
        or base["id"][3] != state["id"][3]
        or base["step"] != STEPS
    ):
        raise ValueError("source checkpoint mismatch")
    if state["step"] and state["extra"]["parent"] != start_policy:
        raise ValueError("parent changed")
    return src, start_policy, base["models"][0]


def adapt(seed, state):
    device = "cuda:0"
    native = state["id"][0] == "native"
    anchored = state["id"][0] == "kl"
    if native:
        actor = actor_from(None, device)
        start_policy = None
        ppo = PPO(actor, device)
        init = tempfile.TemporaryDirectory()
        src = Path(init.name)
        scratch(actor, src, state["id"][3])
        print("MotrixSim PPO from scratch", digest(src / "policy.onnx"))
    else:
        src, start_policy, weights = source(seed, state)
        actor = actor_from(weights, device)
        ppo = PPO(actor, device, lr=3e-6 if anchored else 1e-5, sigma=0.08)
    if anchored:
        ppo.anchor = copy.deepcopy(actor).eval().requires_grad_(False)
    models = [actor, ppo.critic]
    opts = [ppo.opt]
    motrixsim.init_thread_pool(1)
    with tempfile.TemporaryDirectory() as d:
        scene = compile_scene(Path(d))
    sims = []
    for path in sorted((ROOT / "train").glob("*.npz")):
        b = SuperMimicOnnxBundle(src / "policy.onnx", path)
        contract(b, "PGA")
        sim = XYPlayer(b, robot.XML, robot.BAM_JSON, delay_ms=24, loop_mode="hold")
        sim.reset(frame=0)
        obs = sim._build_obs()
        with torch.no_grad():
            np.testing.assert_allclose(
                ppo.dist(as_td(obs[None], device)).mean[0].cpu().numpy(),
                b.act(obs, 0),
                atol=1e-4,
            )
        sims.append(sim)
    if native:
        init.cleanup()
    restore(state, models, opts)
    start = time.monotonic()
    updates = 2048 if native else (1024 if anchored else UPDATES)
    for i in range(state["step"], updates):
        offset = (i * BATCH) % len(sims)
        batch, last = collect(ppo, sims[offset : offset + BATCH], scene, device)
        ppo.update(batch, last, normalize=native)
        seconds = state["wall"] + time.monotonic() - start
        row = {
            "step": i + 1,
            "transitions": (i + 1) * BATCH * LENGTH,
            "seconds": seconds,
            "mean_reward": torch.stack([t[4] for t in batch]).mean().item(),
            "parent": start_policy,
        }
        if anchored:
            row["last_minibatch_kl"] = ppo.last_kl.item()
        with open("train.jsonl", "a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(row, flush=True)
        if (i + 1) % 16 == 0 or Path("checkpoint.request").exists():
            checkpoint(state, i + 1, seconds, models, opts, {"parent": start_policy})
    motion = SimpleNamespace(
        sha256=b.meta["motion_sha256"],
        time_step_total=int(b.meta["motion_length"]),
        cyclic=True,
    )
    export_actor_standalone(
        actor=actor,
        motion=motion,
        path=Path.cwd(),
        run_name=Path.cwd().name,
        term_widths=b.term_widths,
        include_motion_buffers=False,
        kp_fw_legs=b.kp_fw_legs,
        kp_fw_others=b.kp_fw_others,
        kp_fw_per_joint=tuple(map(float, b.meta["kp_fw_per_joint"].split(","))),
        delay_min_lag=4,
        delay_max_lag=12,
        delay_nominal_lag=6,
        anchor_ori_yaw_align="none",
        joint_vel_source="encoder_fd",
    )
