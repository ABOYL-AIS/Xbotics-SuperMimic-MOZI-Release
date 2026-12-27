"""Compare both runtime reward paths with the analytic E6/E7 minus the matching E5 baseline."""
from collections import defaultdict
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from mjlab.tasks.tracking.mdp.rewards import motion_global_anchor_position_error_exp
from rl.tasks.supermimic import rewards as new, robot


def load(name, path):
    spec = importlib.util.spec_from_file_location("rl.tasks.supermimic."+name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_delta(arm, root):
    e7 = root.name == "e7"
    baseline = "PG" if e7 else "P"
    base = root.parent/f"e5/{baseline}-42/source/rl/tasks/supermimic"
    old_xy = load("old_xy", base/"e5_velocity.py")
    with patch.dict(sys.modules, {"rl.tasks.supermimic.e5_velocity": old_xy}):
        old = load("old_reward", base/"rewards.py")
    prev = replace(new.REWARD, anchor_pos_weight=1.5, anchor_pos_std=.11, arm_joint_pos_weight=.22)
    assert old.WEIGHT_XY == 2.5
    cfg = json.loads((Path(__file__).resolve().parents[1]/f"configs/{root.name}.json").read_text())["reward"][arm]
    assert new.REWARD.arm_joint_pos_weight == cfg["arm_joint_pos"]
    assert new.REWARD.anchor_pos_weight == cfg["anchor_pos"]
    assert new.REWARD.anchor_pos_std == cfg["anchor_std_m"]
    assert new.REWARD.arm_joint_pos_std == cfg["arm_std_rad"] == .15
    assert new.WEIGHT_XY == cfg["e5_vel_xy"]
    n = 256
    g = torch.Generator().manual_seed(610)
    def rnd(*shape):
        return torch.randn(n, *shape, dtype=torch.float64, generator=g)
    p, v, w, q = rnd(20, 3)*.08, rnd(20, 3)*.16, rnd(20, 3), rnd(19)*.2
    tp, tv, tw, tq = rnd(20, 3)*.08, rnd(20, 3)*.13, rnd(20, 3), rnd(19)*.12
    v[:, 0] = tv[:, 0] + rnd(3)*.08
    quat = torch.zeros(n, 20, 4, dtype=p.dtype)
    quat[..., 0] = 1.
    rot = torch.eye(3, dtype=p.dtype).expand(n, 20, 3, 3)
    cmd = NS(anchor_pos_w=tp[:, 0], robot_anchor_pos_w=p[:, 0], anchor_lin_vel_w=tv[:, 0],
             robot_anchor_lin_vel_w=v[:, 0], motion=NS(joint_pos=tq), time_steps=torch.arange(n))
    env = NS(command_manager=NS(get_term=lambda name: cmd), scene={"robot": NS(data=NS(joint_pos=q))})
    args = (torch.cat((p[:, 0], quat[:, 0]), -1), p, rot, v, w, torch.cat((q, rnd(19)), -1),
            rnd(19)*.1, rnd(19)*.1, tp, quat, tv, tw, torch.tensor([[-1.,1.]]*19), .02)

    def measure(mod, reward):
        terms = defaultdict(lambda: NS(params={}))
        terms["motion_global_root_pos"] = NS(func=motion_global_anchor_position_error_exp,
                                             params={"command_name": "motion"})
        mod.apply_env_rewards(NS(rewards=terms), reward)
        real = sum(t.weight*t.func(env, **t.params) for t in (terms[k] for k in
                   ("motion_global_root_pos", "motion_arm_joint_pos", "e5_vel_xy", "e1_forward")))
        wm = mod.tracking_reward(*args, cfg=reward, target_joint_pos=tq,
                                 foot_body_indices=robot.FOOT_BODY_INDICES)/.02
        return real, wm

    idx = [robot.TREE_JOINTS.index(side+"_"+joint) for side in ("left","right")
           for joint in ("elbow","shoulder_pitch","shoulder_roll")]
    pos = (p[:, 0]-tp[:, 0]).square().sum(1)
    arm_err = (q[:, idx]-tq[:, idx]).square().mean(1)
    vel = (v[:, 0, :2]-tv[:, 0, :2]).square().sum(1)
    speed = tv[:, 0, :2].norm(dim=1)

    def analytic(weight, width, upper, boost, low, high, sigma):
        t = ((speed-low)/(high-low)).clamp(0., 1.)
        return (weight*torch.exp(-pos/width**2) + upper*torch.exp(-arm_err/.15**2)
                + boost*(3*t*t-2*t**3)*torch.exp(-vel/sigma**2))

    spec = (.8,.11,.8,2.5,.10,.20,.12) if arm == "PA" else (1.2,.15,.8,3.5,.06,.16,.10)
    if e7:
        spec = (1.5, .11 if arm == "PGA" else .14, .55 if arm == "PGA" else .80, 2.5, .10, .20, .12)
    delta = analytic(*spec) - analytic(1.5,.11,.22,2.5,.10,.20,.12)
    errors = [float((a-b-delta).abs().max()) for a,b in zip(measure(new,new.REWARD),measure(old,prev))]
    assert all(e <= 1e-6 for e in errors)
    return dict(n=n, seed=610, dtype="float64", mjlab_max=errors[0], wm_max=errors[1])
