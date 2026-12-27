"""Decode continuous DVIDS windows and estimate 33 landmarks in a separate environment."""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def extract(c, fps, cache, dest):
    src = cache / f"{c['asset']}.mp4"
    if not src.exists():
        tmp = dest / src.name
        subprocess.run(["curl", "-qfsSL", "--max-time", "90", "--retry", "1",
                        "--proto", "=https", c["source"], "-o", str(tmp)], check=True)
        if digest(tmp) != c["sha256"]:
            raise ValueError("Unexpected video download")
        src = tmp
    if digest(src) != c["sha256"]:
        raise ValueError(f"Source changed for {c['id']}")
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 1e-6:
        raise ValueError("Frame rate mismatch")
    start = c["start_frame"]
    for _ in range(start):
        if not cap.grab():
            raise ValueError("Truncated video")
    n = math.ceil(c["source_seconds"] * fps) + 1
    pictures = np.lib.format.open_memmap(dest / (c["id"] + ".npy"), mode="w+",
                                         dtype=np.uint8, shape=(n, 576, 1024, 3))
    poses = []
    with mp.solutions.pose.Pose(model_complexity=1, smooth_landmarks=False) as detector:
        for i in range(n):
            ok, bgr = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - 1000*(start+i)/fps) > 1:
                raise ValueError(f"Timestamp mismatch at frame {start+i}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pictures[i] = rgb
            det = detector.process(rgb)
            if not det.pose_world_landmarks or not det.pose_landmarks:
                raise ValueError(f"Missing pose in {c['id']} at {start+i}")
            poses.append([[[p.x, p.y, p.z, p.visibility] for p in result.landmark]
                          for result in (det.pose_landmarks, det.pose_world_landmarks)])
    cap.release()
    poses = np.asarray_chkfinite(poses)
    points = poses[:, 0, [11,12,13,14,15,16,23,24,25,26,27,28]]
    if np.any((points[..., :2] < 0) | (points[..., :2] > 1)):
        raise ValueError("Limb estimate outside image")
    target = dest / (c["id"] + ".npz")
    np.savez_compressed(target, image=poses[:, 0], world=poses[:, 1])
    vis = points[..., 3]
    return dict(clip=c["id"], source_sha256=digest(src), pose_sha256=digest(target),
                first_frame=start, last_frame=start+n-1, detected_frames=n,
                min_visibility=float(vis.min()), median_visibility=float(np.median(vis)),
                below_half=int((vis < .5).sum()), limb_samples=vis.size)


if __name__ == "__main__":
    config, cache, dest = map(Path, sys.argv[1:])
    cfg = json.loads(config.read_text())
    cache.mkdir(exist_ok=True)
    dest.mkdir()
    modules = Path(mp.__file__).parent / "modules"
    models = {n: digest(modules / n) for n in ("pose_detection/pose_detection.tflite",
                                               "pose_landmark/pose_landmark_full.tflite")}
    rows = [extract(c, cfg["fps"], cache, dest) for c in cfg["clips"]]
    report = dict(config_sha256=digest(config), mediapipe=mp.__version__, opencv=cv2.__version__,
                  models=models, fps=cfg["fps"], clips=rows)
    (dest / "pose.json").write_text(json.dumps(report, indent=2) + "\n")
