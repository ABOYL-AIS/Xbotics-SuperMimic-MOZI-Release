"""One fixed transform for every complete LAFAN1 sequence."""

import hashlib
import json
import os
import re
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from retarget_stage1 import (
    LimbIK,
    compute_body_frames,
    compute_head_yaw_relative,
    export_supermimic_npz,
    load_bvh,
    load_moziv1_model,
    resample_human_clip,
    unit_vec,
)
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/sci-bench"
ZIP = Path(os.environ["LAB_DATA_ROOT"]) / "xbotics-supermimic/lafan1/reference.zip"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def inventory():
    archive = sha(ZIP)
    if (
        archive
        != json.loads((REPO / "configs/stage1.json").read_text())["archive_sha256"]
    ):
        raise ValueError("LAFAN1 archive changed")
    old = json.loads((REPO / "eval/records/e7/split.json").read_text())["train"][
        "clips"
    ]
    rows = []
    with zipfile.ZipFile(ZIP) as z:
        for name in sorted(z.namelist()):
            subject = int(re.fullmatch(r"[a-zA-Z0-9]+_subject([1-5])\.bvh", name)[1])
            raw = z.read(name)
            frames = int(re.search(rb"Frames:\s*(\d+)", raw)[1])
            rows.append(
                {
                    "name": name,
                    "subject": subject,
                    "frames": frames,
                    "split": "test" if subject == 5 else "train",
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "e7_windows": [r["clip"] for r in old if r["source"] == name],
                }
            )
    if (
        len({r["sha256"] for r in rows}) != 77
        or sum(r["frames"] for r in rows) != 496672
    ):
        raise ValueError("LAFAN1 incomplete")
    return {"archive": archive, "rows": rows}


def solve_chain(model, names, home, limits, segments, target):
    """Projected damped Gauss-Newton. All MOZI hinges are at their link origins."""
    ids = [model.joint(n).id for n in names]
    bodies = model.jnt_bodyid[ids]
    np.testing.assert_allclose(
        model.body_quat[bodies], np.tile([1, 0, 0, 0], (len(ids), 1))
    )
    np.testing.assert_allclose(model.jnt_pos[ids], 0)
    axes = model.jnt_axis[ids]
    n, k = len(target), len(ids)
    q = np.tile(home, (n, 1))
    for _ in range(10):
        local = (
            Rotation.from_rotvec((axes * q[:, :, None]).reshape(-1, 3))
            .as_matrix()
            .reshape(n, k, 3, 3)
        )
        rot = np.empty_like(local)
        for j in range(k):
            rot[:, j] = local[:, j] if j == 0 else rot[:, j - 1] @ local[:, j]
        world = np.einsum("tjab,jb->tja", rot, axes)
        J = np.zeros((n, len(segments), k, 3))
        err = np.empty_like(target)
        for i, (last, offset) in enumerate(segments):
            direction = rot[:, last] @ (offset / np.linalg.norm(offset))
            err[:, i] = target[:, i] - direction
            J[:, i, : last + 1] = np.cross(world[:, : last + 1], direction[:, None])
        J = J.transpose(0, 1, 3, 2).reshape(n, -1, k)
        JT = J.transpose(0, 2, 1)
        rhs = (JT @ err.reshape(n, -1, 1))[:, :, 0] + 0.0484 * (home - q)
        delta = np.linalg.solve(JT @ J + 0.08 * np.eye(k), rhs[:, :, None])[:, :, 0]
        q = np.clip(q + np.clip(delta, -0.35, 0.35), *limits.T)
    return gaussian_filter1d(q, 1.5, axis=0, mode="nearest")


def convert(row):
    with zipfile.ZipFile(ZIP) as z, tempfile.TemporaryDirectory() as d:
        p = Path(d) / row["name"]
        p.write_bytes(z.read(row["name"]))
        motion = load_bvh(p, up_axis="y")
    if abs(motion.fps - 30) > 0.001 or motion.num_frames != row["frames"]:
        raise ValueError(row)
    motion.fps = 30.0
    h, _, _ = resample_human_clip(motion, speed=1, ease_s=0, target_fps=50)
    robot, _, q, root, quat, soles = project(h)
    path = ROOT / row["split"] / (Path(row["name"]).stem + ".npz")
    expected = 1 + round((row["frames"] - 1) * 50 / 30)
    if len(q) != expected or path.exists():
        raise ValueError((path, len(q), expected))
    arrays = export_supermimic_npz(
        path,
        robot,
        root_pos=root,
        root_quat_wxyz=quat,
        joint_pos=q,
        contact=soles + root[:, 2:3] <= 0.004,
        fps=50,
        metadata={"retargeter": "MOZI projected direction IK v1", "source": row},
    )
    for a in arrays.values():
        if a.dtype.kind == "f":
            np.asarray_chkfinite(a)
    if np.any(q < robot.joint_limits[:, 0]) or np.any(q > robot.joint_limits[:, 1]):
        raise ValueError("joint limit")
    print(row["split"], path.name, len(q), flush=True)
    return dict(
        **row, file=str(path.relative_to(ROOT)), steps=len(q) - 1, npz=sha(path)
    )


def project(h):
    """Common MOZI projection for a canonical 50 Hz human motion."""
    frames = compute_body_frames(h)
    yaw = np.unwrap(np.arctan2(frames[:, 1, 0], frames[:, 0, 0]))
    robot = load_moziv1_model()
    ik = LimbIK(robot)
    m = ik.model
    q = np.empty((len(frames), 19))
    head = robot.joint_names.index("head")
    q[:, head] = np.clip(compute_head_yaw_relative(h, frames), *robot.soft_limits[head])
    for index, side in enumerate(("right", "left")):

        def direction(a, b, side=side):
            v = unit_vec(h.point(side + "_" + b) - h.point(side + "_" + a))
            return np.einsum("tji,tj->ti", frames, v)

        for chain, segments, goals in [
            (
                "shoulder_pitch shoulder_roll elbow",
                [(1, m.body(side + "_elbow").pos), (2, ik.wrist_offsets[index])],
                [direction("shoulder", "elbow"), direction("elbow", "wrist")],
            ),
            (
                "hip_pitch hip_roll hip_yaw knee ankle_pitch ankle_roll",
                [
                    (2, m.body(side + "_knee").pos),
                    (3, m.body(side + "_ankle_pitch").pos),
                    (5, np.array([0.0, 0.0, 1.0])),
                ],
                [
                    direction("hip", "knee"),
                    direction("knee", "foot"),
                    np.tile([0.0, 0.0, 1.0], (len(q), 1)),
                ],
            ),
        ]:
            names = [side + "_" + s for s in chain.split()]
            ids = [robot.joint_names.index(n) for n in names]
            q[:, ids] = solve_chain(
                m,
                names,
                robot.home_q[ids],
                robot.soft_limits[ids],
                segments,
                np.stack(goals, 1),
            )
    soles = []
    for pose in q:
        ik.forward(pose)
        soles.append(ik.sole_z())
    soles = np.array(soles)
    root = (
        Rotation.from_euler("z", -yaw[0]).apply(
            h.point("pelvis") - h.point("pelvis")[0]
        )
        * 0.20
    )
    root[:, 2] = 0.001 - soles.min(1)
    quat = Rotation.from_euler("z", yaw - yaw[0]).as_quat()[:, [3, 0, 1, 2]]
    return robot, ik, q, root, quat, soles


if __name__ == "__main__":
    lock = inventory()
    save(ROOT / "sources.json", lock)
    with ProcessPoolExecutor(14) as pool:
        records = list(pool.map(convert, lock["rows"]))
    for split in ("train", "test"):
        path = ROOT / (split + ".json")
        save(path, [r for r in records if r["split"] == split])
        print(path.name, sha(path))
