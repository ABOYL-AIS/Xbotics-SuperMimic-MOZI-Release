"""Full batch CPU contract test. All optimization inputs are synthetic and discarded."""
import json
import math
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from mjlab.rl import RslRlVecEnvWrapper
from rl.tasks.supermimic.motion import MotionLibrary
from rl.tasks.supermimic.representations import GenCoordRepresentation
from rl.tasks.supermimic.tasks.task_spec import build_actor_obs_td, make_motion_task
from tools.sim2sim import SuperMimicOnnxBundle

from e1_player import XYPlayer, contract
from s7_lock import DEST, sha
from s7_ppo import PLAN, build, config, export, observations, robot, step


class Fixture:
    num_envs = 4096
    device = "cpu"
    max_episode_length = 100
    action_manager = SimpleNamespace(total_action_dim=19)
    cfg = SimpleNamespace(is_finite_horizon=False)

    def __init__(self):
        self.unwrapped = self

    def reset(self):
        self.i = 0
        return self.sample(), {}

    def sample(self):
        return {"history": torch.randn(self.num_envs, 8, 63),
                "goal_motion": torch.randn(self.num_envs, 442)+.4}

    def step(self, action):
        self.received = action.clone()
        k = (torch.arange(self.num_envs)+self.i) % 8
        self.i += 1
        self.reward, self.failure, self.timeout = k.float()/8-.25, k == 1, k == 2
        return self.sample(), self.reward, self.failure, self.timeout, {}

    def advance(self, td, action, reward, done, timeout):
        torch.testing.assert_close(action, self.received)
        torch.testing.assert_close(timeout, self.timeout)
        torch.testing.assert_close(done.bool(), self.timeout | self.failure)
        return td


@torch.no_grad()
def rollout(algorithm, obs, env):
    st, f = algorithm.storage, env.unwrapped
    samples = []
    clip_count = 0
    timeouts = terminals = 0
    for i in range(24):
        current = obs["mozi"]
        obs = step(algorithm, obs, env, f.advance)
        samples.append(obs["mozi"])
        timeouts += int(f.timeout.sum())
        terminals += int(f.failure.sum())
        torch.testing.assert_close(st.observations["mozi"][i], current)
        action = st.actions[i]
        clip_count += int((action.abs() > 3).sum())
        torch.testing.assert_close(f.received, action.clamp(-3, 3))
        mu, sigma = (p[i] for p in st.distribution_params)
        logp = torch.distributions.Normal(mu, sigma).log_prob(action).sum(-1)
        torch.testing.assert_close(logp, st.actions_log_prob[i, :, 0])
        expected = f.reward + .99*torch.where(f.timeout, st.values[i, :, 0], 0.)
        torch.testing.assert_close(st.rewards[i, :, 0], expected)
        torch.testing.assert_close(st.dones[i, :, 0].bool(), f.timeout | f.failure)
    assert clip_count > 0 and timeouts == terminals == 12288
    samples = torch.cat(samples)
    mean = samples.mean(dim=0)
    std = samples.std(dim=0, unbiased=False)
    for m in (algorithm.actor, algorithm.critic):
        norm = m.obs_normalizer
        assert int(norm.count) == 98304
        torch.testing.assert_close(norm.mean, mean)
        torch.testing.assert_close(norm.std, std)
        torch.testing.assert_close(norm(samples[:32]), (samples[:32]-mean)/(std+norm.eps))
    algorithm.compute_returns(obs)
    # Independent lambda-return recursion, including the open end of the rollout.
    nxt = target = algorithm.critic(obs).double()
    error = 0.
    for i in reversed(range(24)):
        mix = .05*nxt+.95*target
        target = st.rewards[i].double()+.99*torch.where(st.dones[i].bool(), 0., mix)
        nxt = st.values[i].double()
        error = max(error, float((st.returns[i]-target).abs().max()))
    assert error < 2e-5
    return dict(gae_max_abs=error, clipped_values=clip_count, timeouts=timeouts,
                terminals=terminals, normalizer_count=len(samples))


@torch.no_grad()
def parity(actor, path):
    train = DEST/"train.json"
    plan = json.loads((DEST/"plan.json").read_bytes())
    assert sha(train.read_bytes()) == plan["locks"]["train.json"]
    r = json.loads(train.read_bytes())[0]
    base = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7/refs-v1"
    ref = base/r["file"]
    assert r["split"] == "train" and ref.resolve() == base/"train"/ref.name
    assert sha(ref.read_bytes()) == r["npz"]
    motion = MotionLibrary(ref, cyclic=True)
    rep = GenCoordRepresentation(19, torch.tensor([robot.HOME[j] for j in robot.TREE_JOINTS]),
                                 obs_joint_indices=robot.POLICY_IN_TREE_IDX)
    task = make_motion_task(rep, 470)
    assert task.goal_dim == 442 and rep.anchor_ori_yaw_align == "none"
    actor.eval()
    export(actor, path, "synthetic-check", motion)
    bundle = SuperMimicOnnxBundle(path, ref)
    contract(bundle, "PGA")
    assert tuple(robot.JOINTS) == bundle.action_joint_names
    assert tuple(robot.TREE_JOINTS) == bundle.tree_joint_names
    sim = XYPlayer(bundle, robot.XML, robot.BAM_JSON, delay_ms=24, loop_mode="hold")
    sim.reset(frame=0)
    scratch = mujoco.MjData(sim.model)
    previous = sim.data.qpos.copy()

    class Capture:
        @staticmethod
        def mj_step(model, data):
            previous[:] = data.qpos
            mujoco.mj_step(model, data)

    sim._mujoco = Capture()
    err = 0.
    obs_err = 0.
    lag_err = lag_action = 0.
    saturated = 0
    for i in range(48):
        x = sim._build_obs()
        history = torch.from_numpy(np.stack(sim.proprio_hist)).unsqueeze(0)
        if i >= 24:
            history = torch.randn_like(history)*100
            # Independently pack terms as deployed by the player.
            x = np.concatenate([*(b.reshape(-1) for b in np.split(
                history.numpy(), [3, 6, 25, 44], axis=-1)), x[504:]])
        # The frozen MJ player reads xmat from the last mj_step and XY from qpos.
        # Identify the source pose without changing its state or replaying the trial.
        scratch.qpos[:] = previous
        mujoco.mj_kinematics(sim.model, scratch)
        np.testing.assert_allclose(sim.data.xmat[sim.trunk_id], scratch.xmat[sim.trunk_id],
                                   atol=1e-10, rtol=0)
        scratch.qpos[:] = sim.data.qpos
        mujoco.mj_kinematics(sim.model, scratch)
        with patch.object(sim, "data", scratch):
            aligned = sim._build_obs()
        aligned[:504] = x[:504]
        root = torch.tensor(sim.data.qpos[:7], dtype=torch.float32)[None]
        goal = task.extract_training_goal(motion, torch.tensor([sim.time_step]), root)
        train_obs = observations(build_actor_obs_td({"motion":goal}, history))
        obs_err = max(obs_err, float(np.max(np.abs(train_obs["mozi"][0].numpy()-aligned))))
        np.testing.assert_allclose(train_obs["mozi"][0].numpy(), aligned, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(x[:884], aligned[:884])
        np.testing.assert_array_equal(x[944:], aligned[944:])
        lag_err = max(lag_err, float(np.max(np.abs(x-aligned))))
        obs = observations(build_actor_obs_td({"motion":torch.from_numpy(x[504:])[None]}, history))
        np.testing.assert_array_equal(obs["mozi"][0].numpy(), x)
        raw = actor(obs)[0]
        saturated += int((raw.abs() > 3).sum())
        action = bundle.act(x, i)
        np.testing.assert_allclose(action, raw.clamp(-3, 3).numpy(), atol=1e-4, rtol=0)
        err = max(err, float(np.max(np.abs(action-raw.clamp(-3, 3).numpy()))))
        if i < 24:
            lag_action = max(lag_action, float((raw.clamp(-3, 3)-
                             actor(train_obs)[0].clamp(-3, 3)).abs().max()))
            sim.step()
            np.testing.assert_allclose(sim.last_action, action, rtol=0, atol=1e-6)
            limits = robot.policy_hard_limits()
            values = {j:np.clip(robot.HOME[j]+robot.ACTION_SCALE[j]*a, *limits[j])
                      for j, a in zip(robot.JOINTS, action, strict=True)}
            np.testing.assert_allclose(sim.delay_queue[-1], [values[j] for j in robot.TREE_JOINTS])
    assert saturated > 0 and actor.obs_normalizer.count.item() == 98304
    return dict(onnx_max_abs=err, aligned_input_max_abs=obs_err, train_ref=r["name"],
                pose_lag_max_abs=lag_err, pose_lag_action_max_abs=lag_action, player_steps=24,
                stress_probes=24, saturated=saturated, onnx_sha256=sha(path.read_bytes()))


def main():
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError("requires CPU and enabled assertions")
    torch.set_num_threads(1)
    torch.manual_seed(20261229)
    spec, _, opts = config()
    env = RslRlVecEnvWrapper(Fixture(), clip_actions=3.)
    obs = observations(env.reset()[0])
    algo = build(obs)
    sd = algo.actor.distribution.std_param
    assert sd.requires_grad and sd.shape == (19,) and torch.all(sd == 1)
    params = [next(m.mlp.parameters()) for m in (algo.actor, algo.critic)] + [sd]
    before = [v.detach().clone() for v in params]
    result = rollout(algo, obs, env)
    losses = algo.update()
    assert isinstance(algo.optimizer, torch.optim.Adam)
    assert losses and all(math.isfinite(x) for x in losses.values())
    for p, old in zip(params, before, strict=True):
        assert torch.isfinite(p).all() and not torch.equal(p, old)
        assert int(algo.optimizer.state[p]["step"]) == 20
    assert (sd > 0).all() and algo.storage.step == 0
    assert algo.learning_rate != opts["learning_rate"]
    assert all(group["lr"] == algo.learning_rate for group in algo.optimizer.param_groups)
    with tempfile.TemporaryDirectory() as tmp:
        result.update(parity(algo.actor, Path(tmp)/"policy.onnx"))
    print("S7 PPO PASS", json.dumps(dict(result, plan=PLAN, optimizer_steps=20,
          options=opts, spec=spec["ppo"], losses=losses, lr=algo.learning_rate,
          std_range=[sd.min().item(), sd.max().item()]), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
