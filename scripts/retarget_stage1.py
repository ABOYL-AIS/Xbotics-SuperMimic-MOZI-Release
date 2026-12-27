"""Retarget frozen LAFAN1 windows to named MOZI hinges and export 50 Hz references."""

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from tools.retarget_core.exporter import export_supermimic_npz
from tools.retarget_core.loaders import (
    compute_body_frames,
    compute_head_yaw_relative,
    load_bvh,
    resample_human_clip,
    unit_vec,
)
from tools.retarget_core.robot_model import (
    SOLE_X_MAX,
    SOLE_X_MIN,
    SOLE_Y_HALF,
    SOLE_Z,
    VIRTUAL_LANDMARKS,
    load_moziv1_model,
)


class LimbIK:
    def __init__(self, robot):
        self.model = mujoco.MjModel.from_xml_path(str(robot.mjcf_path))
        self.data = mujoco.MjData(self.model)
        self.qids = [self.model.joint(n).qposadr[0] for n in robot.joint_names]
        self.legs = []
        self.arms = []
        for side in ("right", "left"):
            self.legs.append(
                [
                    self.model.body(f"{side}_{j}").id
                    for j in ("hip_yaw", "knee", "ankle_pitch")
                ]
            )
            self.arms.append(
                [self.model.body(f"{side}_{j}").id for j in ("shoulder_roll", "elbow")]
            )
        self.feet = [self.model.body(n).id for n in ("foot", "foot_2")]
        self.wrist_offsets = [
            np.array(VIRTUAL_LANDMARKS[f"{s}_wrist_tip"][1]) for s in ("right", "left")
        ]

    def forward(self, q):
        self.data.qpos[self.qids] = q
        mujoco.mj_kinematics(self.model, self.data)

    def directions(self):
        pos = self.data.xpos
        rot = self.data.xmat.reshape(-1, 3, 3)
        segments = []
        for leg, (shoulder, elbow), offset in zip(
            self.legs, self.arms, self.wrist_offsets
        ):
            hip, knee, ankle = leg
            segments.extend(
                [
                    pos[knee] - pos[hip],
                    pos[ankle] - pos[knee],
                    pos[elbow] - pos[shoulder],
                    rot[elbow] @ offset,
                ]
            )
        return unit_vec(np.array(segments))

    def sole_z(self):
        corners = np.array(
            [
                [x, y, SOLE_Z]
                for x in (SOLE_X_MIN, SOLE_X_MAX)
                for y in (-SOLE_Y_HALF, SOLE_Y_HALF)
            ]
        )
        return np.array(
            [
                self.data.xpos[f, 2]
                + (corners @ self.data.xmat[f].reshape(3, 3)[2]).min()
                for f in self.feet
            ]
        )


def retarget(human, clip, robot, dest, max_nfev=45):
    human, _, _ = resample_human_clip(
        human,
        start_s=clip["first_frame"] / human.fps,
        duration_s=clip["source_seconds"],
        target_fps=50,
        speed=clip["speed"],
        ease_s=clip.get("ease_s", 0.25),
    )
    frames = compute_body_frames(human)
    yaw = np.unwrap(np.arctan2(frames[:, 1, 0], frames[:, 0, 0]))
    head_yaw = compute_head_yaw_relative(human, frames)
    ik = LimbIK(robot)
    ik.forward(robot.home_q)
    neutral = ik.directions()
    target = []
    for side in ("right", "left"):
        for a, b, gain in (
            ("hip", "knee", clip["legs"]),
            ("knee", "foot", clip["legs"]),
            ("shoulder", "elbow", clip["arms"]),
            ("elbow", "wrist", clip["arms"]),
        ):
            vector = unit_vec(human.point(f"{side}_{b}") - human.point(f"{side}_{a}"))
            local = np.einsum("tji,tj->ti", frames, vector)
            target.append(unit_vec((1 - gain) * neutral[len(target)] + gain * local))
    target = np.stack(target, axis=1)
    previous = robot.home_q.copy()
    joints, soles = [], []
    head_index = robot.joint_names.index("head")

    def residual(q, desired, prior, desired_head):
        ik.forward(q)
        up = ik.data.xmat[ik.feet].reshape(-1, 3, 3)[:, :, 2]
        return np.r_[
            (ik.directions() - desired).ravel(),
            0.8 * (up - [0, 0, 1]).ravel(),
            0.22 * (q - robot.home_q),
            0.25 * (q - prior),
            q[head_index] - desired_head,
        ]

    for t, desired in enumerate(target):
        result = least_squares(
            residual,
            previous,
            args=(desired, previous, clip["arms"] * head_yaw[t]),
            bounds=robot.soft_limits.T,
            max_nfev=max_nfev,
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-6,
        )
        if not result.success:
            raise RuntimeError(f"{clip['id']} IK failed at frame {t}: {result.message}")
        previous = result.x
        joints.append(previous)
        ik.forward(previous)
        soles.append(ik.sole_z())
    joints, soles = np.array(joints), np.array(soles)
    root = human.point("pelvis") - human.point("pelvis")[0]
    root = Rotation.from_euler("z", -yaw[0]).apply(root) * clip["root_scale"]
    root[:, 2] = -soles.min(axis=1) + 0.001
    quat = Rotation.from_euler("z", (yaw - yaw[0]) * clip["yaw_gain"]).as_quat()[
        :, [3, 0, 1, 2]
    ]
    contact = soles + root[:, 2:3] <= 0.004
    lo, hi = robot.joint_limits.T
    violations = int(np.count_nonzero((joints < lo) | (joints > hi)))
    if violations or not np.isfinite(joints).all():
        raise ValueError(
            f"{clip['id']}: invalid IK positions, limit violations={violations}"
        )
    path = dest / (clip["id"] + ".npz")
    arrays = export_supermimic_npz(
        path,
        robot,
        root_pos=root,
        root_quat_wxyz=quat,
        joint_pos=joints,
        contact=contact,
        fps=50,
        metadata={"retargeter": "bounded limb-direction IK", "source": clip},
    )
    for k in (
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
    ):
        np.asarray_chkfinite(arrays[k])
    np.testing.assert_allclose(
        np.linalg.norm(arrays["body_quat_w"], axis=-1), 1, atol=2e-6
    )
    if np.any(arrays["joint_pos"] < lo - 1e-6) or np.any(
        arrays["joint_pos"] > hi + 1e-6
    ):
        raise ValueError(f"{clip['id']}: exported hinge outside MJCF range")
    return {
        "clip": clip["id"],
        "frames": len(joints),
        "fps": 50,
        "hard_limit_violations": violations,
        "max_joint_speed_rad_s": float(np.abs(arrays["joint_vel"]).max()),
        "root_xy_path_m": float(
            np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1).sum()
        ),
        "root_turn_rad": float((yaw[-1] - yaw[0]) * clip["yaw_gain"]),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    cfg = json.loads(args.config.read_text())
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != cfg["archive_sha256"]:
        raise ValueError("Unexpected LAFAN1 archive digest")
    args.output.mkdir(parents=True, exist_ok=False)
    robot = load_moziv1_model()
    records = []
    with zipfile.ZipFile(args.archive) as archive, tempfile.TemporaryDirectory() as tmp:
        sources = {}
        for clip in cfg["clips"]:
            name = clip["source"]
            if name not in sources:
                path = Path(tmp) / Path(name).name
                path.write_bytes(archive.read(name))
                sources[name] = load_bvh(path, up_axis="y")
            motion = sources[name]
            if (
                clip["first_frame"] / motion.fps + clip["source_seconds"]
            ) > motion.duration:
                raise ValueError(f"{name}: window extends beyond source")
            records.append(retarget(motion, clip, robot, args.output, cfg.get("ik_max_nfev", 45)))
    (args.output / "quality.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
