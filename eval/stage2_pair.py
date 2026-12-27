"""Gate the interface, then score the frozen policy on synchronized paired endpoints."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import mujoco as mj
import numpy as np
from rl.tasks.supermimic import robot
from tools.sim2sim import SuperMimicOnnxBundle, quat_to_mat

from stage2_backend import (
    MotrixContacts,
    MotrixStepper,
    MujocoContacts,
    compile_scene,
    player,
)

POLICY_SHA = "38b3fe2a3b79d6835bead11407aa747df81925229a9db48e21559b5a885fa9ca"
LIBRARY_SHA = "d122696b527c212f2b7db466ab51d190dd9e5f1d6520d22d6863cd13b6e75589"
CONFIG_SHA = "aa05463321c87eb7a608d93d81b295b271891b8b56395f82b928e8f7fc4464e5"
Q = ["q_" + n for n in robot.TREE_JOINTS]
XYZ = ["root_" + n for n in "xyz"]
ROT = ["rot_" + n for n in "wxyz"]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen(args):
    if sha(args.policy) != args.policy_sha256 or sha(args.config) != CONFIG_SHA:
        raise ValueError("Unexpected checkpoint or reference configuration")
    config = json.loads(args.config.read_text())
    quality = json.loads((args.records / "stage1-fdc2717/quality.json").read_text())
    return load_bundles(args, config, quality)


def load_bundles(args, config, quality, training_digest=LIBRARY_SHA):
    clips = [c["id"] for c in config["clips"]]
    if clips != [c["clip"] for c in quality] or {
        p.stem for p in args.refs.glob("*.npz")
    } != set(clips):
        raise ValueError("Unexpected clip set")
    bundles = {}
    for info in quality:
        n = info["clip"]
        ref = args.refs / (n + ".npz")
        if sha(ref) != info["sha256"]:
            raise ValueError(f"{n}: reference digest")
        b = SuperMimicOnnxBundle(args.policy, motion_npz=ref)
        if (
            b.meta["motion_sha256"] != training_digest
            or b.tree_joint_names != robot.TREE_JOINTS
            or b.action_joint_names != robot.JOINTS
            or b.body_names != robot.TREE_BODIES
            or b.num_frames != 201
            or b.policy_dt != 0.02
        ):
            raise ValueError(f"{n}: policy contract")
        bundles[n] = b
    return config["evaluation"], bundles


def close(a, b, tolerance):
    a, b = np.asarray_chkfinite(a), np.asarray_chkfinite(b)
    np.testing.assert_allclose(a, b, rtol=0, atol=tolerance)
    return float(np.abs(a - b).max())


class Trace:
    """Tap each physical substep without changing the upstream player."""

    def __init__(self, sim, advance, after=None):
        self.sim, self.advance, self.after = sim, advance, after
        self.rows = []
        sim._mujoco = self

    def mj_step(self, m, d):
        target = self.sim.bam.q_target.copy()
        ctrl = d.ctrl[self.sim.bam.act_ids].copy()
        self.advance(m, d)
        self.rows.append((d.qpos.copy(), d.qvel.copy(), target, ctrl))
        if self.after:
            self.after(len(self.rows) - 1)


def interface_gate(b, model, delays, friction_writer=None):
    gate = []
    for delay in delays:
        a, h = player(b, delay), player(b, delay)
        mx = MotrixStepper(h, model)
        # Exercise quaternion and velocity frames even if the first reference is upright.
        p, v = a.data.qpos.copy(), a.data.qvel.copy()
        p[3:7] = np.array([8, 1, 2, 3]) / np.sqrt(78)
        v[:6] = [0.3, -0.2, 0.7, -0.4, 0.9, 0.2]
        p[a.tree_qids] = np.linspace(-0.17, 0.19, 19)
        mx.import_state(p, v)
        mx.read_state()
        close(h.data.qpos, p, 1e-6)
        close(mx.root.get_pose(mx.data)[0], p[[0, 1, 2, 4, 5, 6, 3]], 1e-6)
        close(
            mx.root.get_angular_velocity(mx.data)[0], quat_to_mat(p[3:7]) @ v[3:6], 1e-6
        )
        close(mx.root.get_linear_velocity(mx.data)[0], v[:3], 1e-6)
        for i, name in enumerate(b.action_joint_names):
            close(
                mx.model.get_joint(name).get_dof_pos(mx.data).ravel()[0],
                p[a.policy_qids[i]],
                1e-6,
            )
        mx.import_state(a.data.qpos, a.data.qvel)
        mx.read_state()
        mx.kinematics()

        mj_friction = []

        def record_source(_):
            mj_friction.append(a.model.dof_frictionloss[a.bam.dof_ids].copy())

        left = Trace(a, mj.mj_step, record_source if friction_writer is not None else None)

        def impose_endpoint(index):
            if friction_writer is not None:
                requested = np.asarray_chkfinite(h.model.dof_frictionloss[h.bam.dof_ids])
                applied = [j.get_frictionloss_override(mx.data).item() for j in mx.joints]
                np.testing.assert_array_equal(applied, requested.astype(np.float32))
                source = np.asarray_chkfinite(mj_friction[index])
                if np.any(source < 0) or np.any(requested < 0):
                    raise ValueError("Negative BAM friction budget")
                for name, mj_value, mx_value, actual in zip(
                    b.tree_joint_names, source, requested, applied, strict=True
                ):
                    friction_writer.writerow([
                        delay, index // 5 + 1, index % 5 + 1, name,
                        mj_value, mx_value, actual,
                    ])
            # Only this gate replays source states. Retain the pre-step sensor orientation.
            mx.import_state(*left.rows[index][:2])
            mx.read_state()

        right = Trace(h, mx.mj_step, impose_endpoint)
        targets = [a.data.qpos[a.tree_qids].copy() for _ in range(delay // 4)]
        for k in range(5):
            obs_a, obs_b = a._build_obs(), h._build_obs()
            action_a, action_b = b.act(obs_a, k), b.act(obs_b, k)
            obs_error = close(obs_a, obs_b, 1e-4)
            action_error = close(action_a, action_b, 1e-4)
            action = (
                np.clip(action_a, -a.action_clip, a.action_clip)
                if a.action_clip
                else action_a
            )
            named = dict(
                zip(
                    b.action_joint_names,
                    np.clip(
                        b.default_q_action + b.action_scale * action,
                        b.action_lo,
                        b.action_hi,
                    ),
                    strict=True,
                )
            )
            targets.extend([np.array([named[n] for n in b.tree_joint_names])] * 5)
            a.step()
            h.step()
            expected = targets[5 * k : 5 * k + 5]
            close([r[2] for r in left.rows[-5:]], expected, 1e-7)
            gate.append(
                {
                    "step": k + 1,
                    "delay_ms": delay,
                    "obs_max_abs": obs_error,
                    "action_max_abs": action_error,
                    "target_max_abs_rad": close(
                        [r[2] for r in right.rows[-5:]], expected, 1e-4
                    ),
                    "motor_cmd_max_abs_Nm": close(
                        [r[3] for r in right.rows[-5:]],
                        [r[3] for r in left.rows[-5:]],
                        1e-4,
                    ),
                }
            )
    return gate


def run_pair(b, model, clip, delay, frames, contacts, prefix, limits):
    mj_prefix = []
    at_mj = MotrixContacts(model)
    for backend in ("mj", "mx"):
        sim = player(b, delay)
        if backend == "mx":
            mx = MotrixStepper(sim, model)
            advance, sample = mx.mj_step, mx.sample
            native_ranges = np.asarray([j.range[0] for j in mx.joints])
            lo, hi = np.array([sim.model.joint(n).range for n in b.tree_joint_names]).T
            close(native_ranges, np.stack([lo, hi], axis=1), 1e-6)
        else:
            reader = MujocoContacts(sim)
            advance, sample = mj.mj_step, lambda: reader.sample(sim)
        bits = []

        def after(i):
            if backend == "mx":
                q = np.asarray_chkfinite(mx.data.dof_pos[0, mx.qids]).astype(float)
                outside = np.maximum(np.maximum(native_ranges[:, 0] - q,
                                                q - native_ranges[:, 1]), 0.0)
                axis = int(np.argmax(outside))
                limits.writerow([
                    clip, delay, i + 1, int((i + 1) % 5 == 0),
                    np.count_nonzero(outside),
                    b.tree_joint_names[axis] if outside[axis] else "", outside[axis],
                ])
            hit = sample()
            bits.append(hit)
            same_pose = at_mj.at_mujoco_pose(sim) if backend == "mj" else ("", "")
            contacts.writerow(
                [clip, delay, backend, i + 1, (i + 1) * robot.DT, *hit, *same_pose]
            )

        trace = Trace(sim, advance, after)
        for endpoint in range(1, b.num_frames):
            if endpoint <= 5:
                obs = sim._build_obs()
                action = b.act(obs, endpoint - 1)
                if backend == "mj":
                    mj_prefix.append((obs, action))
                else:
                    other_obs, other_act = mj_prefix[endpoint - 1]
                    prefix.writerow(
                        [
                            clip,
                            delay,
                            endpoint - 1,
                            np.max(np.abs(obs - other_obs)),
                            np.max(np.abs(action - other_act)),
                        ]
                    )
            if sim.step()["frame"] != endpoint - 1 or len(trace.rows) != endpoint * 5:
                raise RuntimeError("Control/physics endpoint mismatch")
            q = np.asarray_chkfinite(sim.data.qpos)
            frames.writerow(
                [
                    clip,
                    delay,
                    backend,
                    endpoint,
                    endpoint * robot.POLICY_DT,
                    *q[:7],
                    *q[sim.tree_qids],
                    *bits[-1],
                ]
            )


def score(args, rules, bundles):
    """Recompute metrics from serialized endpoints and the digest-verified reference."""
    grouped = defaultdict(list)
    archived = args.tracking_report or args.records / "stage1b-f0c1250/evaluation/2048/tracking.json"
    baseline = {
        (r["clip"], r["delay_ms"]): r
        for r in json.loads(archived.read_text())["trials"]
    }
    with (
        gzip.open(args.out / "frames.csv.gz", "rt") as f,
        gzip.open(args.out / "errors.csv.gz", "xt", newline="") as g,
    ):
        writer = csv.writer(g)
        writer.writerow(
            [
                "clip",
                "delay_ms",
                "backend",
                "step",
                "joint_mse",
                "root_xy_sq",
                "root_z_sq",
                "root_rot_sq",
                "height_m",
                "upright_cos",
                "right_contact",
                "left_contact",
            ]
        )
        for row in csv.DictReader(f):
            clip, k = row["clip"], int(row["step"])
            b = bundles[clip]
            q, xyz, rot = (
                np.array([float(row[n]) for n in fields]) for fields in (Q, XYZ, ROT)
            )
            delta = xyz - b.motion["body_pos_w"][k, b.anchor_body_idx]
            quat = b.motion["body_quat_w"][k, b.anchor_body_idx].astype(float)
            angle = 2 * np.arccos(
                np.clip(
                    abs(rot @ quat) / (np.linalg.norm(rot) * np.linalg.norm(quat)), 0, 1
                )
            )
            up = 1 - 2 * (rot[1] ** 2 + rot[2] ** 2)
            vals = [
                np.mean((q - b.motion["joint_pos"][k]) ** 2),
                delta[:2] @ delta[:2],
                delta[2] ** 2,
                angle**2,
                xyz[2],
                up,
                int(row["right_contact"]),
                int(row["left_contact"]),
            ]
            key = clip, int(row["delay_ms"]), row["backend"]
            if k != 1 + len(grouped[key]):
                raise ValueError("Nonconsecutive endpoint")
            grouped[key].append(np.asarray_chkfinite(vals))
            writer.writerow([*key, k, *vals])
    trials = []
    for clip, delay in baseline:
        r = {"clip": clip, "delay_ms": delay}
        for backend in ("mj", "mx"):
            rows = np.array(grouped[clip, delay, backend])
            if rows.shape != (200, 8):
                raise ValueError("Expected 200 paired endpoints")
            j, xy, z, rot = np.sqrt(rows[:, :4].mean(axis=0))
            root = np.hypot(xy, z)
            falls = np.flatnonzero(
                (rows[:, 4] < rules["min_height_m"])
                | (rows[:, 5] < rules["min_upright_cosine"])
            )
            ok = not len(falls)
            r[backend] = {
                "survived": ok,
                "first_fall_s": (int(falls[0]) + 1) * robot.POLICY_DT
                if len(falls)
                else None,
                "success": bool(
                    ok
                    and j <= rules["success_joint_rmse_rad"]
                    and root <= rules["success_root_rmse_m"]
                ),
                "joint_rmse_rad": j,
                "root_rmse_m": root,
                "xy_rmse_m": xy,
                "z_rmse_m": z,
                "rot_rmse_rad": rot,
            }
        src = baseline[clip, delay]
        close(
            [r["mj"]["joint_rmse_rad"], r["mj"]["root_rmse_m"]],
            [src["joint_rmse_rad"], src["root_position_rmse_m"]],
            1e-7,
        )
        if (r["mj"]["survived"], r["mj"]["success"]) != (
            src["survived"],
            src["success"],
        ):
            raise ValueError("Frozen MuJoCo verdict mismatch")
        left, right = (np.array(grouped[clip, delay, bk])[:, 6:] for bk in ("mj", "mx"))
        r["contact_xor_RL_of_200"] = np.count_nonzero(left != right, axis=0).tolist()
        trials.append(r)
    return trials


def contact_summary(path, trials):
    arrays = defaultdict(list)
    probes = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for row in csv.DictReader(f):
            key = row["clip"], int(row["delay_ms"])
            side = row["backend"]
            values = arrays[*key, side]
            if int(row["physics_step"]) != len(values) + 1:
                raise RuntimeError("Nonconsecutive contact endpoint")
            values.append([int(row["right_contact"]), int(row["left_contact"])])
            if side == "mj":
                probes[key].append([int(row["mx_at_mj_R"]), int(row["mx_at_mj_L"])])
    for r in trials:
        key = r["clip"], r["delay_ms"]
        a, b, same = (
            np.array(rows)
            for rows in (arrays[*key, "mj"], arrays[*key, "mx"], probes[key])
        )
        if a.shape != (1000, 2) or b.shape != a.shape or same.shape != a.shape:
            raise RuntimeError("Physics contact log length")
        close(
            np.count_nonzero(a[4::5] != b[4::5], axis=0), r["contact_xor_RL_of_200"], 0
        )
        r["contact_xor_RL_of_1000"] = np.count_nonzero(a != b, axis=0).tolist()
        r["contact_xor_same_mj_pose_RL_of_1000"] = np.count_nonzero(
            a != same, axis=0
        ).tolist()


def limit_feedback_control(b, delay, rules):
    """MuJoCo-only sensitivity run. Remove joint-stop loads solely from BAM's observer."""
    sim = player(b, delay)
    m, d = sim.model, sim.data
    update = sim.bam.update
    active, maximum = 0, 0.0

    def update_without_stop(dt):
        nonlocal active, maximum
        select = d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT
        if not np.any(select):
            return update(dt)
        load = np.zeros(m.nv)
        mj.mj_mulJacTVec(m, d, load, np.where(select, d.efc_force, 0.0))
        original = d.qfrc_constraint.copy()
        active += 1
        maximum = max(maximum, float(np.abs(load).max()))
        try:
            d.qfrc_constraint[:] -= load
            update(dt)
        finally:
            d.qfrc_constraint[:] = original

    sim.bam.update = update_without_stop
    q_errors, root_errors, fall = [], [], None
    for endpoint in range(1, b.num_frames):
        sim.step()
        q = np.asarray_chkfinite(d.qpos)
        q_errors.append(q[sim.tree_qids] - b.motion["joint_pos"][endpoint])
        root_errors.append(q[:3] - b.motion["body_pos_w"][endpoint, b.anchor_body_idx])
        if fall is None and (
            q[2] < rules["min_height_m"]
            or 1 - 2 * (q[4] ** 2 + q[5] ** 2) < rules["min_upright_cosine"]
        ):
            fall = endpoint * robot.POLICY_DT
    j = float(np.sqrt(np.square(q_errors).mean()))
    x = float(np.sqrt(np.square(root_errors).sum(axis=1).mean()))
    return {
        "delay_ms": delay,
        "first_fall_s": fall,
        "survived": fall is None,
        "success": fall is None
        and j <= rules["success_joint_rmse_rad"]
        and x <= rules["success_root_rmse_m"],
        "joint_rmse_rad": j,
        "root_rmse_m": x,
        "limit_active_substeps": active,
        "max_removed_load_Nm": maximum,
    }


def write_table(dest, trials):
    rows = []
    for trial in trials:
        row = {"clip": trial["clip"], "delay_ms": trial["delay_ms"]}
        for side in ("mj", "mx"):
            row.update({f"{side}_{k}": v for k, v in trial[side].items()})
        for k in (
            "contact_xor_RL_of_200",
            "contact_xor_RL_of_1000",
            "contact_xor_same_mj_pose_RL_of_1000",
        ):
            for foot, count in zip(("right", "left"), trial[k], strict=True):
                row[k.replace("RL", foot)] = count
        rows.append(row)
    with dest.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_source(frames, archived, expected_count=3000):
    with gzip.open(frames, "rt") as fresh, gzip.open(archived, "rt") as reference:
        source = (r for r in csv.DictReader(fresh) if r["backend"] == "mj")
        count = 0
        for row, expected in zip(source, csv.DictReader(reference), strict=True):
            fields = ["clip", "delay_ms", "step", "t_s", *XYZ, *ROT, *Q]
            if any(row[k] != expected[k] for k in fields):
                raise ValueError(
                    f"Archived source frame differs at {row['clip']}, step {row['step']}"
                )
            count += 1
    if count != expected_count:
        raise ValueError("Incomplete source replay")
    return count


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("config", "policy", "refs", "records", "out", "scene", "oracle"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--policy-sha256", default=POLICY_SHA)
    cli.add_argument("--tracking-report", type=Path)
    args = cli.parse_args()
    rules, bundles = frozen(args)
    evaluate(args, rules, bundles, "03_left_turn", LIBRARY_SHA)


def evaluate(args, rules, bundles, gate_clip, reference_digest):
    model = compile_scene(args.scene)
    with gzip.open(args.out / "interface_bam.csv.gz", "xt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["delay_ms", "control_step", "substep", "joint",
                         "mj_budget_Nm", "mx_requested_Nm", "mx_readback_Nm"])
        dump(args.out / "interface.json",
             interface_gate(bundles[gate_clip], model, rules["delay_ms"], writer))
    with (
        gzip.open(args.out / "frames.csv.gz", "xt", newline="") as f,
        gzip.open(args.out / "contacts.csv.gz", "xt", newline="") as c,
        (args.out / "free_prefix.csv").open("x", newline="") as p,
        gzip.open(args.out / "mx_limits.csv.gz", "xt", newline="") as l,
    ):
        frames, contacts = csv.writer(f), csv.writer(c)
        prefix = csv.writer(p)
        limits = csv.writer(l)
        limits.writerow(["clip", "delay_ms", "physics_step", "control_endpoint",
                         "axes_outside", "worst_joint", "max_excess_rad"])
        prefix.writerow(
            ["clip", "delay_ms", "control_step_start", "obs_max_abs", "action_max_abs"]
        )
        frames.writerow(
            [
                "clip",
                "delay_ms",
                "backend",
                "step",
                "t_s",
                *XYZ,
                *ROT,
                *Q,
                "right_contact",
                "left_contact",
            ]
        )
        contacts.writerow(
            [
                "clip",
                "delay_ms",
                "backend",
                "physics_step",
                "t_s",
                "right_contact",
                "left_contact",
                "mx_at_mj_R",
                "mx_at_mj_L",
            ]
        )
        for clip, b in bundles.items():
            for delay in rules["delay_ms"]:
                run_pair(b, model, clip, delay, frames, contacts, prefix, limits)
    trials = score(args, rules, bundles)
    expected = sum(b.num_frames - 1 for b in bundles.values()) * len(rules["delay_ms"])
    count = verify_source(args.out / "frames.csv.gz", args.oracle, expected)
    contact_summary(args.out / "contacts.csv.gz", trials)
    write_table(args.out / "paired.csv", trials)
    dump(
        args.out / "paired.json",
        {
            "policy_sha256": args.policy_sha256,
            "library_sha256": reference_digest,
            "config_sha256": sha(args.config),
            "verified_mj_frames": count,
            "packages": {
                n: version(n)
                for n in ("numpy", "onnxruntime", "mujoco", "motrixsim-core")
            },
            "rules": rules,
            "trials": trials,
        },
    )
    controls = [
        {"clip": clip, **limit_feedback_control(b, d, rules)}
        for clip, b in bundles.items()
        for d in rules["delay_ms"]
    ]
    dump(args.out / "mj_limit_sensitivity.json", controls)
    for bk in ("mj", "mx"):
        print(
            bk,
            "survived",
            sum(t[bk]["survived"] for t in trials),
            "success",
            sum(t[bk]["success"] for t in trials),
        )


if __name__ == "__main__":
    main()
