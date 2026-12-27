"""24 ms matched starts. Keep closed-loop servo logs separate from open-loop forecasts."""

import csv
import gzip
import json
import sys
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch
from rl.tasks.supermimic import robot
from rl.tasks.supermimic.models import Dynamics, roll_action_history
from rl.tasks.supermimic.representations import GenCoordRepresentation
from tools.sim2sim import SuperMimicOnnxBundle, quat_to_mat

from stage2_backend import MotrixStepper, MujocoContacts, compile_scene, player, SOLES
from stage2_pair import LIBRARY_SHA, POLICY_SHA, sha, dump, close

H = 16
CLIPS = ["01_stand", "02_slow_walk", "h04_run"]
CHECKS = {
    "warm": "49a350068c3322c531c981b1ee39426cb7120588d3a4842a27256998b7132251",
    "end": "cc0ea47723cc70f5488118e9a1659d14613e9071be2a84174ce1c4dffa706219",
    "expanded": "00c29a30dec8946b970c827f34c63cc6b2772a86858136180da798f61523e6de",
}


def write(name, rows):
    op = gzip.open if name.suffix == ".gz" else open
    with op(name, "xt", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def state(s):
    p, v = s.data.qpos, s.data.qvel
    return np.r_[p[:7], p[s.tree_qids], v[:3], quat_to_mat(p[3:7]) @ v[3:6], v[s.tree_dids]]


def context(s):
    # SimContext.from_env order, nominal mass/inertia/gain ratios, zero encoder bias.
    g, b = s.model.geom(SOLES[0]), s.bam
    return np.r_[
        g.friction[:2],
        g.solref,
        s.model.body_ipos[s.trunk_id],
        1,
        1,
        np.zeros(19),
        b.vin,
        b.vin_drop_gain,
        b.friction_scale,
        s.delay_steps,
        np.ones(19),
    ]


@torch.no_grad()
def forecast(path, x, actions, ctx, hidden=512):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    assert weights["action_history_len"] == 4
    stats = weights["sim_context"]
    close(stats["mean"][[0, 7, 8, 28, 31, 32]], [1.125, 1.05, 1.5, 7.85, 8, 1.2], 1e-6)
    cond = (torch.tensor(ctx, dtype=torch.float32) - stats["mean"]) / stats["scale"]
    rep = GenCoordRepresentation(19, torch.zeros(19), obs_joint_indices=robot.POLICY_IN_TREE_IDX)
    rep.dt, rep.substep_coeff = 0.02, 0.6
    net = Dynamics(rep, 19, 51, torch.ones(19), torch.zeros(19), (hidden,) * 3, 4)
    net.load_state_dict(weights["dynamics"], strict=True)
    net.eval()
    full = torch.tensor(x, dtype=torch.float32)
    aux, r = rep.extract_aux_state(full), rep.represent(full)
    close(rep.reconstruct_full_state(aux, r), full, 2e-5)
    history = torch.zeros(len(x), 4, 19)
    result = []
    for i, act in enumerate(torch.tensor(actions, dtype=torch.float32).unbind(1)):
        history = roll_action_history(history, act)
        if i >= 3:
            aux, r = net(r, history, aux, cond.expand(len(x), -1))
            result.append(rep.reconstruct_full_state(aux, r).numpy())
    return np.asarray_chkfinite(np.stack(result, axis=1))


def branch(s, model):
    # Rebuild MX at each MJ boundary with identical servo memory. No state forcing thereafter.
    h = player(s.bundle, 24)
    mx = MotrixStepper(h, model)
    mx.import_state(s.data.qpos, s.data.qvel)
    mx.read_state()
    mx.kinematics()
    close(state(s), state(h), 1e-5)
    h.delay_queue.clear()
    h.delay_queue.extend(a.copy() for a in s.delay_queue)
    for key in ("q_target", "q_target_smooth", "_prev_motor_torque"):
        setattr(h.bam, key, getattr(s.bam, key).copy())
    # Match BAM external load, removing the source dry friction exactly once.
    ids = s.bam.dof_ids
    h.data.qfrc_actuator[ids] = s.data.qfrc_actuator[ids]
    h.data.qfrc_constraint[ids] = s.data.qfrc_constraint[ids] - s.bam._dof_friction_forces()
    h.data.qfrc_bias[ids] = s.data.qfrc_bias[ids]
    return h, mx


class Servo:
    def __init__(self, s):
        self.s = s
        self.reader = MujocoContacts(s)
        self.rows = []
        s._mujoco = self

    def mj_step(self, m, d):
        b = self.s.bam
        tau = d.ctrl[b.act_ids].copy()
        lo, hi = m.actuator_forcerange[b.act_ids].T
        pwm = (b.q_target_smooth - d.qpos[b.qpos_ids]) * b.kp_fw * b.ERROR_GAIN * b.ERROR_GAIN_RATIO
        mj.mj_step(m, d)
        close(d.actuator_force[b.act_ids], np.clip(tau, lo, hi), 1e-8)
        self.reader.sample(self.s)
        scratch = self.reader.scratch
        speeds = []
        jac = np.empty((3, m.nv))
        for contact in scratch.contact:
            if self.reader.floor not in contact.geom:
                continue
            for foot in self.reader.soles:
                if foot in contact.geom:
                    mj.mj_jac(m, scratch, jac, None, contact.pos, m.geom_bodyid[foot])
                    speeds.append(np.linalg.norm(jac[:2] @ d.qvel))
        self.rows.append(
            dict(
                substep=len(self.rows) + 1,
                points=len(speeds),
                sum_speed_m_s=sum(speeds),
                pwm_hits=int(sum(abs(pwm) >= b.MAX_PWM)),
                **dict(zip(robot.TREE_JOINTS, tau, strict=True)),
            )
        )


def rollout(b, model, version, clip, paths, out):
    s = player(b, 24)
    assert list(s.bam.joint_names) == list(robot.TREE_JOINTS)
    assert list(b.action_joint_names) == list(robot.JOINTS)
    close(s.tree_qids, s.bam.qpos_ids, 0)
    close(s.model.jnt_qposadr[s.model.actuator_trnid[s.bam.act_ids, 0]], s.tree_qids, 0)
    servo = Servo(s)
    reader = MujocoContacts(s)
    starts = list(range(0, 32, 8) if clip == "h04_run" else range(0, 192, H))
    states, acts, bits = [state(s)], [np.zeros(19)] * 3, []
    forks = {}
    diff = []
    for k in range(200):
        if k in starts:
            forks[k] = branch(s, model)
        # Pure world-translation perturbation of the robot on a homogeneous plane.
        obs = s._build_obs()
        prev = s.data.qpos[:2].copy()
        s.data.qpos[0] += 0.10
        shifted = s._build_obs()
        s.data.qpos[:2] = prev
        diff.append(close(b.act(obs, k), b.act(shifted, k), 0))
        s.step()
        acts.append(s.last_action.copy())
        states.append(state(s))
        bits.append(reader.sample(s))
    states = np.array(states)
    limits = s.model.actuator_forcerange[s.bam.act_ids]
    assert np.all(s.model.actuator_forcelimited[s.bam.act_ids])
    write(out / f"{version}-{clip}-servo.csv.gz", servo.rows)
    target = b.motion["body_pos_w"][:, b.anchor_body_idx, :2]
    tau = np.array([[r[n] for n in robot.TREE_JOINTS] for r in servo.rows])
    n = 200 if clip != "h04_run" else 40
    sample = servo.rows[: 5 * n]
    sat = (tau[: 5 * n] <= limits[:, 0]) | (tau[: 5 * n] >= limits[:, 1])
    summary = dict(
        version=version,
        clip=clip,
        steps=n,
        torque_hits=int(sat.sum()),
        torque_total=sat.size,
        peak_ratio=float(np.max(abs(tau[: 5 * n]) / limits[:, 1])),
        pwm_hits=sum(r["pwm_hits"] for r in sample),
        slip_m_s=sum(r["sum_speed_m_s"] for r in sample) / sum(r["points"] for r in sample),
        ref_net_m=np.linalg.norm(target[n] - target[0]),
        net_m=np.linalg.norm(states[n, :2] - states[0, :2]),
        xy_rmse_m=np.sqrt(
            np.mean(np.sum((states[1 : n + 1, :2] - target[1 : n + 1]) ** 2, axis=1))
        ),
        shift_action_max=max(diff),
    )
    actual = np.stack([states[i + 1 : i + H + 1] for i in starts])
    contacts = np.stack([bits[i : i + H] for i in starts])
    seq = np.stack([acts[i : i + H + 3] for i in starts])
    rows, mx_states, mx_bits = [], [], []
    for i, (h, mx) in forks.items():
        poses, hits = [], []
        for action in acts[i + 3 : i + 3 + H]:
            # Bypass the Actor, retaining the same delay and low-level servo.
            with patch.object(b, "act", return_value=action):
                h.step()
            close(h.last_action, action, 0)
            poses.append(state(h))
            hits.append(mx.sample())
        mx_states.append(poses)
        mx_bits.append(hits)
    raw = dict(
        starts=starts,
        actions=seq,
        states=states,
        target=target,
        context=context(s),
        limits=limits,
        mj=actual,
        mj_hits=contacts,
        mx=np.array(mx_states),
        mx_hits=np.array(mx_bits),
    )
    for label, path in paths.items():
        pred = forecast(path, states[starts], seq, context(s))
        hit = []
        for p in pred.reshape(-1, 51):
            s.data.qpos[:7], s.data.qpos[s.tree_qids] = p[:7], p[7:26]
            hit.append(reader.sample(s))
        raw[label], raw[label + "_hits"] = pred, np.array(hit).reshape(-1, H, 2)
    for a, z in [("mx", "mj")] + [(w, e) for w in paths for e in ("mj", "mx")]:
        err = raw[a] - raw[z]
        xor = raw[a + "_hits"] != raw[z + "_hits"]
        for j, start in enumerate(starts):
            for t in range(H):
                rows.append(
                    dict(
                        version=version,
                        clip=clip,
                        start=start,
                        h=t + 1,
                        pair=a + "-" + z,
                        xy_sq_m2=float(np.sum(err[j, t, :2] ** 2)),
                        joint_mse=float(np.mean(err[j, t, 7:26] ** 2)),
                        right=int(xor[j, t, 0]),
                        left=int(xor[j, t, 1]),
                    )
                )
    np.savez_compressed(out / f"{version}-{clip}.npz", **raw)
    return summary, rows


def main(repo, runs, base, held, out):
    model = compile_scene(out)
    source = runs / "stage1b-f0c1250/train"
    v2 = runs / "wp2-cb6f88d/train/checkpoints/iter0384"
    paths = dict(
        warm=runs / "stage3-6577f83/warm/checkpoints/iter0256/world_model.pt",
        end=source / "world_model.pt",
        expanded=v2 / "world_model.pt",
    )
    assert {k: sha(p) for k, p in paths.items()} == CHECKS
    rec = repo / "eval/records"
    info = json.loads((rec / "wp2-cfe9d15/selection.json").read_text())
    split = json.loads((rec / "wp2-cfe9d15/train/split.json").read_text())
    policies = [
        ("v1", source / "checkpoints/policy_iter2048.onnx", POLICY_SHA, LIBRARY_SHA),
        ("v2", v2 / "policy.onnx", info["hashes"]["policy.onnx"], split["training_sha256"]),
    ]
    summary, rows = [], []
    for version, policy, digest, library in policies:
        assert sha(policy) == digest
        for clip in CLIPS:
            train = not clip.startswith("h")
            ref = (base if train else held) / (clip + ".npz")
            quality = rec / (
                "stage1-fdc2717/quality.json" if train else "stage4-1ae55bd/refs/quality.json"
            )
            assert sha(ref) == next(
                q["sha256"] for q in json.loads(quality.read_text()) if q["clip"] == clip
            )
            b = SuperMimicOnnxBundle(policy, motion_npz=ref)
            assert b.meta["motion_sha256"] == library
            line, detail = rollout(b, model, version, clip, paths, out)
            print(line, flush=True)
            summary.append(line)
            rows.extend(detail)
    write(out / "servo.csv", summary)
    write(out / "windows.csv.gz", rows)
    agg = []
    for line in summary:
        for pair in sorted({r["pair"] for r in rows}):
            for h in (1, 4, 8, 12, 16):
                group = [
                    r
                    for r in rows
                    if r["version"] == line["version"]
                    and r["clip"] == line["clip"]
                    and r["pair"] == pair
                    and r["h"] <= h
                ]
                last = [r for r in group if r["h"] == h]
                agg.append(
                    dict(
                        version=line["version"],
                        clip=line["clip"],
                        pair=pair,
                        h=h,
                        windows=len(last),
                        xy_mm=1000 * np.sqrt(np.mean([r["xy_sq_m2"] for r in last])),
                        joint_rad=np.sqrt(np.mean([r["joint_mse"] for r in last])),
                        xor=sum(r["right"] + r["left"] for r in group),
                        foot_steps=2 * len(group),
                    )
                )
    write(out / "forecast.csv", agg)
    dump(out / "weights.json", CHECKS)
    metrics = [json.loads(x) for x in (source / "metrics.jsonl").read_text().splitlines()]
    write(
        out / "stability.csv",
        [
            dict(
                step=r["iteration"] + 1,
                **{
                    k: r[k]
                    for k in (
                        "Loss/state",
                        "Loss/root_pos",
                        "Loss/joint_pos",
                        "Policy/grad_norm",
                        "Policy/reward",
                        "Train/mean_episode_length",
                    )
                },
            )
            for r in metrics
        ],
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
