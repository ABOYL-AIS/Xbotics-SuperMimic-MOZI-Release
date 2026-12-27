"""Lift hip-relative MediaPipe world landmarks to MOZI's canonical space."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from tools.retarget_core.loaders import HumanMotion
from retarget_stage1 import load_moziv1_model, retarget


def canonical(path, fps, clip):
    with np.load(path, allow_pickle=False) as f:
        image, world = f["image"], f["world"]
    # Proper rotation to forward, anatomical left, up for a front-facing person.
    w = world[:, :, [2, 0, 1]] * [-1., 1., -1.]
    pelvis, chest, head = [w[:, pair].mean(axis=1) for pair in ([23,24], [11,12], [7,8])]
    neck = (chest + head) / 2
    limb_ids = [24,26,28,32,12,14,16, 23,25,27,31,11,13,15]
    pos = np.concatenate((np.stack([pelvis, chest, neck, head], axis=1), w[:, limb_ids]), axis=1)
    # Constant weak-perspective scale. No monocular camera-depth translation.
    pixels = image[..., :2] * [1024, 576]
    hips = pixels[:, [23,24]].mean(axis=1)
    torso = pixels[:, [11,12]].mean(axis=1) - hips
    m_per_px = np.median(np.linalg.norm(chest - pelvis, axis=1) / np.linalg.norm(torso, axis=1))
    pos -= pelvis[:, None]
    pos[:, :, 1] += (hips[:, 0:1] - hips[0, 0]) * m_per_px
    pos = sosfiltfilt(butter(3, 4, fs=fps, output="sos"), pos, axis=0)
    # No reliable relative head rotation. The direction IK ignores segment quaternions.
    rot = np.zeros((*pos.shape[:2], 4))
    rot[..., 0] = 1.
    return HumanMotion(fps, pos, rot, clip, head_yaw_ccw=np.zeros(len(pos)))


if __name__ == "__main__":
    config, poses, refs = map(Path, sys.argv[1:])
    cfg = json.loads(config.read_text())
    robot = load_moziv1_model()
    refs.mkdir()
    quality = []
    for c in cfg["clips"]:
        motion = canonical(poses / (c["id"] + ".npz"), cfg["fps"], c)
        row = retarget(motion, c, robot, refs, max_nfev=400)
        with np.load(refs / (c["id"] + ".npz"), allow_pickle=False) as f:
            q = f["joint_pos"]
            lo, hi = robot.joint_limits.T
            row["export_violations"] = int(np.count_nonzero((q < lo) | (q > hi)))
            row["max_range_rad"] = float(np.ptp(q, axis=0).max())
            if q.shape != (201, 19) or row["export_violations"]:
                raise ValueError("Invalid exported trajectory")
        quality.append(row)
    (refs / "quality.json").write_text(json.dumps(quality, indent=2, allow_nan=False) + "\n")
