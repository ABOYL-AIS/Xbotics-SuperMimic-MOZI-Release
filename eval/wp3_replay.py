"""Reproject audited 24 ms control endpoints with a shared, full-trajectory camera."""
import csv
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from rl.tasks.supermimic import robot
from tools.sim2sim import build_mozi_model

from render_stage4 import marker

BASE = "13e13936c1cbd20c56ac87f4863b86371d721a3f"
WP2 = "1d797207ba970ce1bcb8a9212a66baef046c4d67"
WP1 = "264ae30c92f20120e3c81d7ddc6738c769a57a7d"
V1 = "38b3fe2a3b79d6835bead11407aa747df81925229a9db48e21559b5a885fa9ca"
V2 = "d5fc3530db81d38e4da9a556c176382af91820ff770594a3a44f8754523f08b8"
RUNS = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic"
DATA = Path(os.environ["LAB_DATA_ROOT"]) / "xbotics-supermimic"
ROOT = Path(__file__).resolve().parents[1]
W, H = 744, 440
ENGINES = ("mj", "mx")
SHOTS = {"turn": ("base", "03_left_turn"), "arms": ("base", "04_arm_gesture"),
         "dance": ("base", "05_upper_body_dance"), "walk": ("held", "h01_walk_pose"),
         "run": ("held", "h04_run"), "v2": ("expanded", "h04_run")}
INPUTS = {}


def read(rev, name):
    path = f"{rev}:eval/records/{name}"
    data = subprocess.check_output(["git", "-C", str(ROOT), "show", path])
    INPUTS[path] = hashlib.sha256(data).hexdigest()
    return data


def check_reports():
    specs = {
        "base": (BASE, "stage2-2bc2d70", 15, 15, 12, 12),
        "held": (BASE, "stage4-1ae55bd", 12, 9, 3, 3),
        "expanded": (WP2, "wp2-cfe9d15/v2/held", 12, 12, 3, 3),
        "expanded_base": (WP2, "wp2-cfe9d15/v2/base", 15, 15, 12, 10),
        "video": (WP1, "wp1-009d456", 9, 9, 3, 6),
    }
    reports, frames = {}, {}
    for key, (rev, folder, count, survived, mj_ok, mx_ok) in specs.items():
        report = json.loads(read(rev, folder + "/paired.json"))
        trials = report["trials"]
        if (report["policy_sha256"] != (V2 if key.startswith("expanded") else V1)
                or len(trials) != count or report["rules"] != dict(delay_ms=[16, 24, 32],
                min_height_m=.12, min_upright_cosine=.5, success_joint_rmse_rad=.3, success_root_rmse_m=.08)):
            raise ValueError(key)
        for engine, expected in zip(ENGINES, (mj_ok, mx_ok)):
            if sum(t[engine]["success"] for t in trials) != expected or sum(
                    t[engine]["survived"] for t in trials) != survived:
                raise ValueError(key)
        reports[key] = {t["clip"]: t for t in trials if t["delay_ms"] == 24}
        if key in ("base", "held", "expanded"):
            raw = gzip.decompress(read(rev, folder + "/frames.csv.gz"))
            frames[key] = [r for r in csv.DictReader(io.StringIO(raw.decode())) if r["delay_ms"] == "24"]
    mapping = json.loads(read(BASE, "stage0c-1f20906/mapping.json"))
    if len({r["name"] for r in mapping}) != 19 or [
            (r["policy"], r["tree"]) for r in mapping if r["policy"] != r["tree"]
    ] != [(4, 6), (6, 4), (13, 15), (15, 13)]:
        raise ValueError("Mapping")
    ablation = json.loads(read(BASE, "stage0c-1f20906/shoulder/results.json"))
    np.testing.assert_allclose([ablation[k]["shoulder_mx_minus_mj_step244_rad"]
                                for k in ("original", "no_ground", "no_self", "no_contacts")],
                               [1.667188, -.128601, .193098, .025243], atol=1e-6)
    wp1 = json.loads(read(WP1, "wp1-009d456/video.json"))
    video = RUNS / "wp1-009d456/wp1.mp4"
    INPUTS["wp1.mp4"] = hashlib.sha256(video.read_bytes()).hexdigest()
    if INPUTS["wp1.mp4"] != wp1["files"]["wp1.mp4"]["sha256"]:
        raise ValueError("Use the archived WP1 master")
    return reports, frames, wp1["cases"]


def camera(renderer, data, centers, radii, angles=(125, -18)):
    # Bound every articulated geom and reference sphere in both engines for the entire shot.
    cam = mj.MjvCamera()
    cam.lookat[:] = (np.min(centers - radii[:, None], axis=0) +
                     np.max(centers + radii[:, None], axis=0)) / 2
    cam.azimuth, cam.elevation = angles
    for distance in np.arange(.56, 4, .04):
        cam.distance = distance
        renderer.update_scene(data, camera=cam)
        a, b = renderer.scene.camera
        eye = (a.pos + b.pos) / 2
        basis = np.stack([np.cross(a.forward, a.up), a.up, a.forward])
        x, y, z = ((centers - eye) @ basis.T).T
        if np.min(z - radii) <= a.frustum_near or np.max(z + radii) >= a.frustum_far:
            continue
        bound = (np.maximum((abs(x)+radii)*H/W, abs(y)+radii) /
                 ((z-radii)*a.frustum_top/a.frustum_near)).max()
        if bound < .93:
            return cam, float(bound)
    raise ValueError("No safe camera")


def replay(out):
    reports, frames, videos = check_reports()
    split = json.loads(read(BASE, "stage4-1ae55bd/split.json"))
    model, _ = build_mozi_model(robot.XML, json.loads(robot.BAM_JSON.read_text()), robot.TREE_JOINTS)
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    data = mj.MjData(model)
    qids = [model.joint(n).qposadr[0] for n in robot.TREE_JOINTS]
    mask = model.geom_bodyid != 0
    shots = {}
    with mj.Renderer(model, height=H, width=W) as renderer:
        for name, (suite, clip) in SHOTS.items():
            trial = reports[suite][clip]
            train = suite == "base"
            folder = DATA / "stage1-fdc2717" if train else RUNS / "stage4-1ae55bd/refs"
            path = folder / (clip + ".npz")
            lock = next(t for t in split["training" if train else "heldout"] if t["clip"] == clip)
            INPUTS[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            if INPUTS[path.name] != lock["npz_sha256"]:
                raise ValueError(clip)
            with np.load(path, allow_pickle=False) as ref:
                xy = ref["root_pos_w"][:, :2]
                peak = 1 + int(np.argmax(np.linalg.norm(ref["joint_pos"][1:]-ref["joint_pos"][0], axis=1)))
            poses, centers, falls, stats = [], [], {}, {}
            for engine in ENGINES:
                rows = [r for r in frames[suite] if r["clip"] == clip and r["backend"] == engine]
                if [int(r["step"]) for r in rows] != list(range(1, 201)):
                    raise ValueError(clip)
                poses.append([])
                fall = trial[engine]["first_fall_s"]
                falls[engine] = None if fall is None else round(fall * 50)
                first = None
                for k, r in enumerate(rows, 1):
                    data.qpos[:7] = [float(r["root_"+n]) for n in "xyz"] + [float(r["rot_"+n]) for n in "wxyz"]
                    data.qpos[qids] = [float(r["q_"+n]) for n in robot.TREE_JOINTS]
                    mj.mj_forward(model, data)
                    if first is None and (data.qpos[2] < .12 or 1-2*sum(data.qpos[4:6]**2) < .5):
                        first = k
                    poses[-1].append(data.qpos.copy())
                    centers.append(data.geom_xpos[mask].copy())
                if first != falls[engine] or first != ({"mj": 57, "mx": 44}[engine] if name == "run" else None):
                    raise ValueError("Fall mismatch")
                pos = np.array(poses[-1])[:, :2]
                stats[engine] = dict(net_m=float(np.linalg.norm(pos[-1]-pos[0])),
                                     last_gap_m=float(np.linalg.norm(pos[-1]-xy[-1])))
            centers.append(np.c_[xy, np.full(len(xy), .009)])
            radii = np.r_[np.tile(model.geom_rbound[mask], 400), np.full(len(xy), .009)]
            cam, bound = camera(renderer, data, np.vstack(centers), radii)
            shots[name] = dict(clip=clip, peak_step=peak, fall_steps=falls, stats=stats,
                               max_ndc=bound, distance_m=cam.distance, trial=trial)
            np.savez(out / (name + ".npz"), ref=xy, roots=np.array(poses)[:, :, :2])
            images = np.lib.format.open_memmap(out / (name + ".npy"), mode="w+", dtype=np.uint8,
                                               shape=(200, 2, H, W, 3))
            for t in range(200):
                for i in range(2):
                    data.qpos[:] = poses[i][t]
                    mj.mj_forward(model, data)
                    renderer.update_scene(data, camera=cam)
                    for p in xy[::5]:
                        marker(renderer.scene, p, .0035, (.09, .75, .63, .9))
                    marker(renderer.scene, xy[t+1], .009, (.22, 1., .74, 1.))
                    images[t, i] = renderer.render()
            images.flush()
            print(name, peak, bound, stats, flush=True)
    (out / "replay.json").write_text(json.dumps(dict(inputs=INPUTS, shots=shots, videos=videos,
             wp1=reports["video"]), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
