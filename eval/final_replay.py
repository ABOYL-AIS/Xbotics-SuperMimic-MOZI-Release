"""Re-render both engines' measured poses. No physics integration or interpolation."""
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

from wp3_replay import (DATA, ENGINES, H, ROOT, RUNS, V1, W, build_mozi_model,
                        camera, marker, mj, np, robot)

REC = ROOT / "eval/records"
RUN = "h04_run"
WALK = "02_slow_walk"
# name, record, policy, suite, reference, delay, camera angles
SIDE, FRONT, HIGH = (110, -14), (173, -10), (75, -43)
SHOTS = [
    ("slow", "v1", "V1", "base", WALK, 24, [SIDE]),
    ("fall", "v1", "V1", "held", RUN, 24, [SIDE]),
    ("back", "e2", "C-123", "held", RUN, 24, [SIDE, HIGH]),
    ("yaw", "e4", "YL-42", "held", RUN, 24, [SIDE, HIGH]),
    ("pose", "e7", "PGA-42", "held", RUN, 24, [SIDE, HIGH]),
    ("repeat", "e7", "PGA-123", "held", RUN, 24, [SIDE, HIGH]),
    ("walk", "e7", "PGA-42", "base", WALK, 24, [SIDE]),
    ("dance", "e7", "PGA-123", "held", "h03_dance", 24, [FRONT, (145, -12)]),
    ("peak", "e7", "PGA-123", "held", RUN, 32, [SIDE, (40, -23)]),
    ("arms", "e7", "PGA-42", "video", "arm_circles", 24, [FRONT, (135, -12)]),
    ("trunk", "e7", "PGA-123", "video", "trunk_circles", 24, [(145, -15)]),
    ("leg", "e7", "PGA-42", "video", "single_leg", 24, [FRONT, SIDE]),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return list(csv.DictReader(stream))


def open_loop():
    folder = REC / "stage0c-1f20906"
    joints = folder / "sine_torque.csv.gz"
    roots = folder / "sine_torque-base.csv"
    mapping = json.loads((folder / "mapping.json").read_text())
    assert [j["name"] for j in sorted(mapping, key=lambda j: j["tree"])] == list(robot.TREE_JOINTS)
    assert sum(j["policy"] != j["tree"] for j in mapping) == 4
    q = {(int(r["step"]), r["joint"]): r for r in rows(joints)}
    base = rows(roots)
    assert len(q) == 250*19 and [int(r["step"]) for r in base] == list(range(1, 251))
    pose = [[[r[b+"_"+n] for n in ("x_m", "y_m", "z_m", "qw", "qx", "qy", "qz")] +
             [q[i, n][b+"_q_rad"] for n in robot.TREE_JOINTS]
             for i, r in enumerate(base, 1)] for b in ENGINES]
    return np.asarray_chkfinite(pose, float), dict(clip="sine_torque", frames=digest(joints),
                                                   base=digest(roots), views=[SIDE])


def closed_loop(phase, key, suite, clip, delay, views):
    if phase == "v1":
        base = REC / {"base": "stage2-2bc2d70", "held": "stage4-1ae55bd"}[suite]
        ref = (DATA/"stage1-fdc2717" if suite == "base" else RUNS/"stage4-1ae55bd/refs") / (clip+".npz")
        policy = V1
        trials = rows(REC/"wp3-df3f1fd/v1.csv")
        trial, = [r for r in trials if r["clip"] == clip and int(r["delay_ms"]) == delay]
    else:
        base = RUNS/phase/"evaluation"/key/suite
        ref = base/"refs"/(clip+".npz")
        policy, = [r["policy_sha256"] for r in rows(REC/phase/"summary.csv")
                   if r["key"] == key and r["suite"] == suite]
        trial, = [r for r in rows(REC/phase/"trials.csv") if r["key"] == key
                  and r["clip"] == clip and int(r["delay"]) == delay]
    assert json.loads((base/"paired.json").read_text())["policy_sha256"] == policy
    expected, = [r for r in json.loads((REC/"e7/split.json").read_text())[suite]["clips"] if r["clip"] == clip]
    assert digest(ref) == expected["npz_sha256"]
    with np.load(ref, allow_pickle=False) as motion:
        xyz = motion["body_pos_w"][:201, 0].astype(float)
        q = motion["joint_pos"][1:201]
    frames = base/"frames.csv.gz"
    measured = [r for r in rows(frames) if r["clip"] == clip and int(r["delay_ms"]) == delay]
    info = dict(phase=phase, key=key, clip=clip, suite=suite, delay=delay, views=views,
                policy=policy, frames=digest(frames), reference=digest(ref))
    poses = []
    for b in ENGINES:
        data = [r for r in measured if r["backend"] == b]
        assert [int(r["step"]) for r in data] == list(range(1, 201))
        a = np.asarray_chkfinite([[r["root_"+n] for n in "xyz"] + [r["rot_"+n] for n in "wxyz"] +
                                  [r["q_"+n] for n in robot.TREE_JOINTS] for r in data], float)
        poses.append(a)
        err = np.linalg.norm(a[:, :3]-xyz[1:], axis=1)
        root = float(np.sqrt(np.mean(err**2)))
        joint = float(np.sqrt(np.mean((a[:, 7:]-q)**2)))
        falls = np.flatnonzero((a[:, 2] < .12) | (1-2*(a[:, 4:6]**2).sum(1) < .5))
        first = int(falls[0])+1 if falls.size else None
        ok = first is None and root <= .08 and joint <= .30
        assert abs(root-float(trial[b+"_root_rmse_m"])) < 1e-9
        assert abs(joint-float(trial[b+"_joint_rmse_rad"])) < 1e-9
        assert ok == (trial[b+"_success"] in ("1", "True"))
        assert first == ({"mj": 57, "mx": 44}[b] if phase == "v1" and clip == RUN else None)
        info[b] = dict(root=root, joint=joint, fall=first, success=ok, peak_mm=1000*float(err.max()),
                       peak_step=int(err.argmax())+1)
        if clip == RUN and phase != "v1":
            d = xyz[-1, :2]-xyz[0, :2]
            cm = float(100*(a[-1, :2]-xyz[0, :2]) @ d / np.linalg.norm(d))
            assert abs(cm-float(trial[b+"_cm"])) < 1e-4 and round(100*np.linalg.norm(d), 2) == 82.33
            info[b]["cm"] = cm
    return np.array(poses), xyz, info


def replay(out):
    model, _ = build_mozi_model(robot.XML, json.loads(robot.BAM_JSON.read_text()), robot.TREE_JOINTS)
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    data = mj.MjData(model)
    ids = list(range(7)) + [model.joint(n).qposadr[0] for n in robot.TREE_JOINTS]
    assert len(set(ids)) == 26
    mask = model.geom_bodyid != 0
    opened, meta = open_loop()
    cases = {"pulse": (opened, None, meta)}
    for name, *spec in SHOTS:
        cases[name] = closed_loop(*spec)
    with mj.Renderer(model, height=H, width=W) as renderer:
        for name, (poses, ref, info) in cases.items():
            centers = []
            for pose in poses.reshape(-1, 26):
                data.qpos[ids] = pose
                mj.mj_forward(model, data)
                centers.append(data.geom_xpos[mask].copy())
            radii = np.tile(model.geom_rbound[mask], poses.shape[1]*2)
            if ref is not None:
                centers.append(np.c_[ref[:, :2], np.full(len(ref), .009)])
                radii = np.r_[radii, np.full(len(ref), .009)]
                np.savez(out/(name+".npz"), ref=ref, roots=poses[:, :, :3], elbows=poses[:, :, [10, 19]])
            info["bounds"] = []
            for view, angles in enumerate(info["views"]):
                cam, bound = camera(renderer, data, np.vstack(centers), radii, angles)
                info["bounds"].append(bound)
                images = np.lib.format.open_memmap(out/f"{name}{view}.npy", mode="w+", dtype=np.uint8,
                                                   shape=(poses.shape[1], 2, H, W, 3))
                for k, pair in enumerate(poses.transpose(1, 0, 2)):
                    for i, pose in enumerate(pair):
                        data.qpos[ids] = pose
                        mj.mj_forward(model, data)
                        renderer.update_scene(data, camera=cam)
                        if ref is not None:
                            for p in ref[::5, :2]:
                                marker(renderer.scene, p, .0035, (.09, .75, .63, .9))
                            marker(renderer.scene, ref[k+1, :2], .009, (.22, 1., .74, 1.))
                        images[k, i] = renderer.render()
                images.flush()
                print(name, view, bound, flush=True)
    (out/"replay.json").write_text(json.dumps({k: v[2] for k, v in cases.items()}, indent=2,
                                              allow_nan=False)+"\n")


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
