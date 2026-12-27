"""Score an exported MOZI ONNX for every frozen clip and delay, without resets after falls."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from rl.tasks.supermimic import robot
from tools.sim2sim import MoziSuperMimicSim2Sim, SuperMimicOnnxBundle


def replay(bundle, delay, expected, clip, rules, writer):
    sim = MoziSuperMimicSim2Sim(
        bundle, robot.XML, robot.BAM_JSON, delay_ms=delay, loop_mode="hold"
    )
    sim.reset(frame=0)
    q_errors, root_errors, rotations = [], [], []
    first_fall = None
    for endpoint in range(1, bundle.num_frames):
        result = sim.step()
        if result["frame"] != endpoint - 1:
            raise ValueError("Reference frame and integrated interval differ")
        q = sim.data.qpos[sim.tree_qids].copy()
        xyz = sim.data.qpos[:3].copy()
        quat = sim.data.qpos[3:7].copy()
        q_ref = expected["joint_pos"][endpoint]
        x_ref = expected["body_pos_w"][endpoint, bundle.anchor_body_idx]
        r_ref = expected["body_quat_w"][endpoint, bundle.anchor_body_idx]
        np.asarray_chkfinite(np.r_[q, xyz, quat])
        upright = 1 - 2 * (quat[1] ** 2 + quat[2] ** 2)
        if first_fall is None and (
            xyz[2] < rules["min_height_m"] or upright < rules["min_upright_cosine"]
        ):
            first_fall = endpoint
        angle = 2 * np.arccos(
            np.clip(
                abs(np.dot(quat, r_ref))
                / (np.linalg.norm(quat) * np.linalg.norm(r_ref)),
                0,
                1,
            )
        )
        q_errors.append(q - q_ref)
        root_errors.append(xyz - x_ref)
        rotations.append(angle)
        writer.writerow(
            [
                clip,
                delay,
                endpoint,
                endpoint * robot.POLICY_DT,
                upright,
                *xyz,
                *x_ref,
                *quat,
                *r_ref,
                *q,
                *q_ref,
            ]
        )
    joint_rmse = float(np.sqrt(np.mean(np.square(q_errors))))
    root_rmse = float(np.sqrt(np.mean(np.sum(np.square(root_errors), axis=1))))
    survived = first_fall is None
    return {
        "clip": clip,
        "delay_ms": delay,
        "steps": len(q_errors),
        "first_fall_step": first_fall,
        "survived": survived,
        "success": survived
        and joint_rmse <= rules["success_joint_rmse_rad"]
        and root_rmse <= rules["success_root_rmse_m"],
        "joint_rmse_rad": joint_rmse,
        "root_position_rmse_m": root_rmse,
        "root_rotation_rmse_rad": float(np.sqrt(np.mean(np.square(rotations)))),
    }


def write_errors(frames, output):
    """Derive squared errors from the archived endpoint values at CSV precision."""
    with gzip.open(frames, "rt", newline="") as source, gzip.open(
        output, "xt", newline=""
    ) as dest:
        reader = csv.DictReader(source)
        joints = [f"q_{name}" for name in robot.TREE_JOINTS]
        writer = csv.writer(dest)
        writer.writerow([
            "clip", "delay_ms", "step", "joint_mse_rad2", "root_position_error_m2",
            "root_rotation_error_rad2", "root_z_m", "upright_cosine",
        ])
        for row in reader:
            def squared_delta(col):
                return (float(row[col]) - float(row["ref_" + col])) ** 2

            q2 = sum(squared_delta(j) for j in joints) / len(joints)
            x2 = sum(squared_delta("root_" + axis) for axis in "xyz")
            a, b = ([float(row[p + axis]) for axis in "wxyz"] for p in ("rot_", "ref_rot_"))
            cos = abs(sum(x * y for x, y in zip(a, b))) / (math.hypot(*a) * math.hypot(*b))
            rot2 = (2 * math.acos(min(1, cos))) ** 2
            writer.writerow([row["clip"], row["delay_ms"], row["step"], q2, x2, rot2,
                             float(row["root_z"]), float(row["upright_cosine"])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "policy", "references", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    rules = cfg["evaluation"]
    args.output.mkdir(parents=True, exist_ok=False)
    trials, summary = [], []
    with gzip.open(args.output / "frames.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "clip",
                "delay_ms",
                "step",
                "t_s",
                "upright_cosine",
                *(f"{kind}_{axis}" for kind in ("root", "ref_root") for axis in "xyz"),
                *(f"{kind}_{axis}" for kind in ("rot", "ref_rot") for axis in "wxyz"),
                *(f"{kind}_{n}" for kind in ("q", "ref_q") for n in robot.TREE_JOINTS),
            ]
        )
        for info in cfg["clips"]:
            clip = info["id"]
            ref = args.references / (clip + ".npz")
            bundle = SuperMimicOnnxBundle(args.policy, motion_npz=ref)
            if (
                bundle.tree_joint_names != robot.TREE_JOINTS
                or bundle.action_joint_names != robot.JOINTS
                or bundle.body_names != robot.TREE_BODIES
                or bundle.policy_dt != robot.POLICY_DT
            ):
                raise ValueError("ONNX name/order or timing contract mismatch")
            with np.load(ref, allow_pickle=False) as f:
                if (
                    tuple(f["joint_names"]) != bundle.tree_joint_names
                    or tuple(f["body_names"]) != bundle.body_names
                ):
                    raise ValueError(f"{clip}: reference name/order mismatch")
                values = {k: f[k] for k in ("joint_pos", "body_pos_w", "body_quat_w")}
            records = [
                replay(bundle, d, values, clip, rules, writer)
                for d in rules["delay_ms"]
            ]
            trials.extend(records)
            summary.append(
                {
                    "clip": clip,
                    "trials": len(records),
                    "successes": sum(r["success"] for r in records),
                    "survivors": sum(r["survived"] for r in records),
                    "success_rate": float(np.mean([r["success"] for r in records])),
                    "survival_rate": float(np.mean([r["survived"] for r in records])),
                    **{
                        k: float(np.sqrt(np.mean([r[k] ** 2 for r in records])))
                        for k in (
                            "joint_rmse_rad",
                            "root_position_rmse_m",
                            "root_rotation_rmse_rad",
                        )
                    },
                }
            )
    write_errors(args.output / "frames.csv.gz", args.output / "errors.csv.gz")
    report = {
        "policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "rules": rules,
        "clips": summary,
        "trials": trials,
    }
    (args.output / "tracking.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
