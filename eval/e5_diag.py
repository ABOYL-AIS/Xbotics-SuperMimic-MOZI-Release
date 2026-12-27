"""Reconstruct 200 control endpoints and rescore them with the frozen E4 WM objective."""
import csv
import gzip
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.append(os.environ["MTX_SITE"])
import mujoco as mj
import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat
from rl.tasks.supermimic import robot
from rl.tasks.supermimic.rewards import REWARD, tracking_reward, forward_score
from e5_velocity import velocity_score, WEIGHT_XY
from wp4_probe import SuperMimicOnnxBundle, state, context, forecast, player, sha


class Monitor:
    def __init__(self, sim):
        self.sim = sim
        self.samples = []
        sim._mujoco = self

    def mj_step(self, m, d):
        b = self.sim.bam
        before = b.q_target_smooth.copy()
        mj.mj_step(m, d)
        self.samples.append((d.actuator_force[b.act_ids].copy(), d.qvel[b.dof_ids].copy(),
                             d.qpos[b.qpos_ids].copy(), before))


def margins(sim, samples):
    tor, vel, pos, command = np.array(samples).transpose(1, 0, 2)
    m, b = sim.model, sim.bam
    assert tuple(b.joint_names) == robot.TREE_JOINTS and len(tor) == 1000
    limits = m.actuator_forcerange[b.act_ids]
    assert np.all(m.actuator_forcelimited[b.act_ids]) and np.allclose(-limits[:, 0], limits[:, 1])
    lo, hi = m.jnt_range[m.actuator_trnid[b.act_ids, 0]].T
    ratios = dict(torque=abs(tor)/limits[:, 1], speed_vs_slew=abs(vel)/b.max_velocity,
                  position=abs(2*pos-lo-hi)/(hi-lo),
                  target_slew=abs(np.diff(command, axis=0))/(m.opt.timestep*b.max_velocity))
    return dict(samples=len(tor), speed_proxy_rad_s=b.max_velocity,
                joints={name: {k: dict(n=len(v), near=int(sum(v[:, i] >= .9)),
                                       fraction=float(np.mean(v[:, i] >= .9)), peak=float(v[:, i].max()))
                               for k, v in ratios.items()} for i, name in enumerate(robot.TREE_JOINTS)})


def ledger(b, bodies, joints, actions):
    tensor = lambda x: torch.as_tensor(np.asarray(list(x) if isinstance(x, tuple) else x), dtype=torch.float32)
    target = [tensor(b.motion[k][1:]) for k in
              ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")]
    goal = tensor(b.motion["joint_pos"][1:])
    soft = robot.soft_limits(margin_deg=5., include_home=True)
    hard = robot.policy_hard_limits()
    scale = tensor([robot.ACTION_SCALE[n] for n in robot.JOINTS])
    fields = {k: 0. for k in vars(REWARD) if k.endswith("_weight")}
    zero = replace(REWARD, **fields)

    def measure(body, q, a):
        p, quat, v, w = body
        args = (torch.cat((p[:, 0], quat[:, 0]), -1), p, matrix_from_quat(quat), v, w,
                torch.cat((q, torch.zeros_like(q)), -1), a[2:], a[1:-1], *target,
                tensor([soft[n] for n in robot.TREE_JOINTS]), .02)

        def score(cfg):
            return tracking_reward(*args, cfg=cfg, target_joint_pos=goal, prev_last_action=a[:-2],
                                   action_scale=scale, action_to_tree_idx=torch.tensor(robot.TREE_IN_POLICY_IDX),
                                   action_hard_limits=tensor([hard[n] for n in robot.JOINTS]),
                                   foot_body_indices=robot.FOOT_BODY_INDICES) / .02
        forward = score(zero)
        ref = target[2][:, 0]
        assert torch.allclose(forward, 2*forward_score(v[:, 0], ref))
        terms = {k[:-7]: score(replace(zero, **{k: getattr(REWARD, k)}))-forward for k in fields}
        terms["e1_forward"] = forward
        assert torch.allclose(sum(terms.values()), score(REWARD), atol=1e-5)
        terms["total_e4"] = score(REWARD)
        terms["e5_vel_xy_if_added"] = WEIGHT_XY*velocity_score(v[:, 0], ref)
        high = torch.linalg.vector_norm(ref[:, :2], dim=-1) >= .2
        return {label: dict(n=int(mask.sum()), **{k: float(x[mask].mean()) for k, x in terms.items()})
                for label, mask in (("all", torch.ones_like(high)), ("high", high))}
    # No reference motor commands exist. Use inverse-scaled reference joint targets as a proxy.
    return dict(actual=measure(list(map(tensor, zip(*bodies))), tensor(joints), tensor(actions[1:])),
                ideal_joint_command_proxy=measure(target, goal, tensor(b.motion["joint_pos"])[
                    [0]+list(range(201))][:, list(robot.POLICY_IN_TREE_IDX)]/scale))


def main(out):
    ck = out.parent / "e4/YL-42/train/checkpoints/iter6000"
    ref = out.parent / "stage4-1ae55bd/refs/h04_run.npz"
    wm = ck / "world_model.pt"
    onnx = ck / "policy.onnx"
    assert sha(onnx) == "550d7efc970a717d176e0ba69529057b10e2393dab6046bc703d52ddba4610d9"
    assert sha(wm) == "a82be814521dd94320ef215ad80a635c82cd1825bd4814823b32d18c25a5c6cf"
    b = SuperMimicOnnxBundle(onnx, motion_npz=ref)
    s = player(b, 24)
    assert tuple(b.body_names) == robot.TREE_BODIES
    mon = Monitor(s)
    ids = [s.model.body(n).id for n in b.body_names]
    data = mj.MjData(s.model)
    states, actions, bodies = [state(s)], [np.zeros(19)]*3, []
    for _ in range(200):
        s.step()
        states.append(state(s))
        actions.append(s.last_action.copy())
        data.qpos[:], data.qvel[:] = s.data.qpos, s.data.qvel
        mj.mj_forward(s.model, data)
        jac = np.zeros((len(ids), 2, 3, s.model.nv))
        for j, i in enumerate(ids):
            mj.mj_jacBody(s.model, data, jac[j, 0], jac[j, 1], i)
        bodies.append((data.xpos[ids], data.xquat[ids], *(jac@data.qvel).transpose(1, 0, 2)))
    x = np.array(states)
    with gzip.open(out.parent/"e4/evaluation/YL-42/held/frames.csv.gz", "rt") as f:
        cols = ["root_x", "root_y", "root_z", "rot_w", "rot_x", "rot_y", "rot_z"]
        cols += ["q_"+n for n in robot.TREE_JOINTS]
        rows = [[float(r[k]) for k in cols] for r in csv.DictReader(f)
                if r["backend"] == "mj" and r["clip"] == "h04_run" and r["delay_ms"] == "24"]
    err = float(np.max(abs(x[1:, :26]-rows)))
    assert err < 1e-6, err
    pred = forecast(wm, x[:-1], np.array([actions[i:i+4] for i in range(200)]), context(s), hidden=768)
    target = b.motion["body_pos_w"][:, 0, :2]
    axis = target[-1]-target[0]
    axis /= np.linalg.norm(axis)
    act, est = x[1:, 26:28], pred[:, 0, 26:28]
    delta = (est-act)@axis
    result = dict(arm="YL-42", step=6000, delay_ms=24, clip=ref.stem, frames=len(rows),
                  policy_sha256=sha(onnx), wm_sha256=sha(wm), ref_sha256=sha(ref), max_pose_diff=err,
                  wm_one_step_m_s=dict(actual=float((act@axis).mean()), predicted=float((est@axis).mean()),
                      signed_bias=float(delta.mean()), over_steps=int(sum(delta>0)),
                      xy_bias=(est-act).mean(0).tolist(), along_rmse=float(np.mean(delta**2)**.5),
                      xy_rmse=float(np.mean(np.sum((est-act)**2, axis=1))**.5)),
                  weighted_per_step_before_dt=ledger(b, bodies, x[1:, 7:26], actions),
                  limits=margins(s, mon.samples))
    (out/"diag.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["wm_one_step_m_s"], result["weighted_per_step_before_dt"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
