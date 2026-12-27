"""Replay the E0 commands and verify the additional reward in both implementations."""
import csv
import gzip
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from rl.tasks.supermimic import rewards, robot
from rl.tasks.supermimic.rewards import DEFAULT_TRACKING_REWARD_CFG as CFG, matrix_from_quat, tracking_reward
from rl.tasks.supermimic.tasks.env_cfgs import gencoord_env_cfg
from rl.tasks.supermimic.utils.forward_kinematics import ForwardKinematics
from tools.sim2sim import SuperMimicOnnxBundle

from stage2_backend import player
from stage2_pair import POLICY_SHA, sha
from wp4_probe import state, write


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def reward(sim, x, a, t, term):
    # x = [post-step states], a includes three previous commands in A order.
    x = tensor(x).reshape(-1, 51)
    a = tensor(a).reshape(-1, len(t) + 3, 19)
    m = sim.bundle.motion

    def ref(key):
        return tensor(m[key][t]).repeat(len(a), *([1] * (m[key].ndim - 1)))

    fk = ForwardKinematics(sim.model, [sim.model.body(n).id for n in robot.TREE_BODIES],
                           sim.tree_qids, range(len(robot.TREE_BODIES)))
    p, q, v, w = fk(x[:, :3], x[:, 3:7], x[:, 7:26], x[:, 26:29], x[:, 29:32], x[:, 32:])
    soft = robot.soft_limits(margin_deg=5, include_home=True)
    hard = robot.policy_hard_limits()

    def score(cfg):
        r = tracking_reward(
            x[:, :7], p, matrix_from_quat(q), v, w, torch.cat([x[:, 7:26], x[:, 32:]], -1),
            a[:, 3:].reshape(-1, 19), a[:, 2:-1].reshape(-1, 19),
            ref("body_pos_w"), ref("body_quat_w"), ref("body_lin_vel_w"), ref("body_ang_vel_w"),
            tensor([soft[n] for n in robot.TREE_JOINTS]), robot.POLICY_DT, cfg=cfg,
            target_joint_pos=ref("joint_pos"), prev_last_action=a[:, 1:-2].reshape(-1, 19),
            action_scale=tensor([robot.ACTION_SCALE[n] for n in robot.JOINTS]),
            action_to_tree_idx=torch.tensor(robot.TREE_IN_POLICY_IDX),
            action_hard_limits=tensor([hard[n] for n in robot.JOINTS]),
            foot_body_indices=robot.FOOT_BODY_INDICES)
        return np.asarray_chkfinite(r.numpy(), dtype=float)

    with patch.object(rewards, "WEIGHT", 0.):
        original = score(CFG)
    result = score(CFG)
    command = SimpleNamespace(robot_anchor_lin_vel_w=v[:, 0], anchor_lin_vel_w=ref("body_lin_vel_w")[:, 0],
                              robot_anchor_quat_w=q[:, 0], anchor_quat_w=ref("body_quat_w")[:, 0],
                              robot_anchor_ang_vel_w=w[:, 0], anchor_ang_vel_w=ref("body_ang_vel_w")[:, 0])
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term={"motion": command}.__getitem__))
    real_delta = (term.func(env, **term.params) * term.weight * robot.POLICY_DT).numpy()
    np.testing.assert_allclose(result - original, real_delta, rtol=0, atol=1e-7)
    return original, real_delta, result


def rollout(b):
    s = player(b, 24)
    states, actions = [state(s)], [np.zeros(19)] * 3
    for _ in range(200):
        s.step()
        actions.append(s.last_action.copy())
        states.append(state(s))
    return s, np.array(states), np.array(actions)


def counterfactuals(b):
    m = b.motion
    assert b.anchor_body_idx == 0 and tuple(b.tree_joint_names) == robot.TREE_JOINTS
    x = np.column_stack([m[k][:, 0] if k.startswith("body") else m[k] for k in
                         ("body_pos_w", "body_quat_w", "joint_pos", "body_lin_vel_w",
                          "body_ang_vel_w", "joint_vel")])
    cmd = (b.ref_joint_pos_A - b.default_q_action) / b.action_scale
    a = np.vstack([np.zeros((3, 19)), cmd[:-1]])
    yield "ideal", x, a
    frozen = x[[0] * len(x)]
    frozen[:, 26:] = 0
    yield "freeze", frozen, np.vstack([a[:3], np.repeat(a[3:4], 200, axis=0)])
    fixed = x.copy()
    fixed[:, :2], fixed[:, 26:28] = x[0, :2], 0
    yield "no_xy", fixed, a


def main(runs, base, dest):
    from rl.tasks.supermimic.e1_forward import forward_score
    assert not torch.cuda.is_available()
    cfg = gencoord_env_cfg(base, recipe="gencoord-moziv1", cyclic=True)
    term = cfg.rewards["e1_forward"]
    # Directionality, lateral invariance, overshoot, low-speed cutoff and gradients.
    vel = tensor([[0., 0., 0.], [.06, 0., 0.], [.06, 1., 0.], [-.06, 0., 0.], [.12, 0., 0.]])
    vel.requires_grad_()
    score = forward_score(vel, tensor([[.06, 0., 0.]]))
    assert score[1] == score[2] == 1 and score[3] < score[0] == 0 and score[4] < score[1]
    score.sum().backward()
    assert vel.grad[0, 0] > 0 and vel.grad[4, 0] < 0 and torch.isfinite(vel.grad).all()
    assert forward_score(vel, tensor([[.01, 0., 0.]])).count_nonzero() == 0
    source = runs / "e0-d1826c6-Y8853h/terms.csv.gz"
    assert sha(source) == "fc62dba3c6c7740a61b8762e3debd814b43129d1cab8d93093d5eb682c3829b6"
    with gzip.open(source, "rt") as f:
        archived = [r for r in csv.DictReader(f) if r["clip"] == "02_slow_walk"]
    policies = {
        "v1": (runs / "stage1b-f0c1250/train/checkpoints/policy_iter2048.onnx", POLICY_SHA),
        "v2": (runs / "wp2-cb6f88d/train/checkpoints/iter0384/policy.onnx",
               "d5fc3530db81d38e4da9a556c176382af91820ff770594a3a44f8754523f08b8"),
        "e0": (runs / "e0-2058d3b-full/train/checkpoints/iter1000/policy.onnx",
               "efc116641a5a4a73f3c5b2e8682a36b0ebaf4ced309bb2ae4c00ab87d923bdaf"),
    }
    rows, detail = [], []
    for clip in ("02_slow_walk", "01_stand"):
        cases = {}
        for version, (p, digest) in policies.items():
            assert sha(p) == digest
            b = SuperMimicOnnxBundle(p, motion_npz=base / (clip + ".npz"))
            sim, x, a = rollout(b)
            cases[version] = (x, a)
        for name, x, a in counterfactuals(b):
            cases[name] = x, a
        stand = SuperMimicOnnxBundle(policies["v1"][0], motion_npz=base / "01_stand.npz")
        _, x, a = rollout(stand)
        x[:, :2] += cases["ideal"][0][0, :2] - x[0, :2]
        cases["stand_mj"] = x, a
        for name, (x, a) in cases.items():
            old, extra, new = reward(sim, x[1:], a, np.arange(200), term)
            if clip == "02_slow_walk" and name != "e0":
                frozen = [float(r["total"]) for r in archived if r["case"] == name]
                np.testing.assert_allclose(old, frozen, rtol=0, atol=2e-7)
            if clip == "01_stand":
                np.testing.assert_array_equal(old, new)
            rows.append(dict(clip=clip, case=name, old=old.sum(), extra=extra.astype(float).sum(),
                             new=new.sum(), max_real_bptt_delta=float(np.abs(new-old-extra).max())))
            print(rows[-1], flush=True)
            detail.extend(dict(clip=clip, case=name, step=i+1, old=old[i], real_extra=extra[i],
                               bptt_new=new[i]) for i in range(200))
    write(dest / "ledger.csv", rows)
    write(dest / "steps.csv.gz", detail)
    s = {r["case"]: r["new"] for r in rows if r["clip"] == "02_slow_walk"}
    assert s["ideal"] > s["no_xy"] > s["stand_mj"] and s["no_xy"]/s["ideal"] < .972
    assert min(s["v1"], s["e0"]) > s["stand_mj"]


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
