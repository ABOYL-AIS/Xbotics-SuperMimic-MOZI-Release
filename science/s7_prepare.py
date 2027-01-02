"""CPU-only, write-once 100STYLE conversion. No policy or score input."""
import argparse
import json
import os
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from data import (project, compute_body_frames, load_bvh, resample_human_clip,
                  export_supermimic_npz, unit_vec, sha as file_sha)
from s7_plan import ARCHIVE, catalog, encode, manifests, reject, sha

ZIP = Path(os.environ["LAB_DATA_ROOT"])/"xbotics-supermimic/100style_raw/100STYLE.zip"
BASE = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7/refs-v1"


def quality(path, human, robot, ik):
    """Read back float32 exports. Recompute FK by name on every frame."""
    with np.load(path, allow_pickle=False) as saved:
        a = dict(saved)
    for value in a.values():
        if value.dtype.kind == "f":
            np.asarray_chkfinite(value)
    q = a["joint_pos"]
    m, d = ik.model, ik.data
    n = len(q)
    if (a["joint_names"].tolist() != list(robot.joint_names) or q.shape != (human.num_frames,19)
            or a["body_names"].tolist() != [m.body(i).name for i in range(1,m.nbody)]
            or a["fps"].item() != 50):
        raise ValueError("invalid exported names, duration or rate")
    sites = [m.site(s+"_foot").id for s in ("right","left")]
    body = np.empty((n, m.nbody-1, 3))
    rot = np.empty((n, m.nbody-1, 4))
    foot = np.empty((n, 2, 3))
    sole = np.empty((n, 2))
    for t in range(n):
        d.qpos[:3] = a["root_pos_w"][t]
        d.qpos[3:7] = a["root_quat_w"][t]
        d.qpos[ik.qids] = q[t]
        mujoco.mj_forward(m, d)
        body[t], rot[t], foot[t] = d.xpos[1:], d.xquat[1:], d.site_xpos[sites]
        sole[t] = ik.sole_z()
    contact = a["contact"].astype(bool)
    if np.any((contact != (sole <= .004)) & (np.abs(sole-.004) > 1e-6)):
        raise ValueError("foot contact mismatch")
    speed = np.linalg.norm(np.gradient(foot[:,:,:2], .02, axis=0), axis=-1)
    supported = np.any(contact & (speed <= .60), axis=1)
    # Compare eight human and MOZI bone directions in their respective torso frames.
    frames = compute_body_frames(human)
    expected = []
    for side in ("right_", "left_"):
        for x,y in (("hip","knee"),("knee","foot"),("shoulder","elbow"),("elbow","wrist")):
            v = unit_vec(human.point(side+y) - human.point(side+x))
            expected.append(np.einsum("tji,tj->ti", frames, v))
    d.qpos[:7] = [0,0,0,1,0,0,0]
    observed = np.empty((n, 8, 3))
    for t, pose in enumerate(q):
        ik.forward(pose)
        observed[t] = ik.directions()
    dots = np.sum(observed * np.stack(expected, axis=1), axis=-1)
    angles = np.rad2deg(np.arccos(np.clip(dots,-1,1)))
    vel = np.max(np.abs(a["joint_vel"]),axis=1)
    lo,hi = robot.joint_limits.T
    metrics = dict(
        mean_ik_deg=float(angles.mean()), p95_ik_deg=float(np.percentile(angles,95)),
        peak_rad_s=float(vel.max()), p999_rad_s=float(np.percentile(vel,99.9)),
        fk_m=float(max(np.abs(body-a["body_pos_w"]).max(),np.abs(foot-a["foot_pos_w"]).max())),
        fk_quat=float(np.minimum(np.linalg.norm(rot-a["body_quat_w"],axis=2),
                                np.linalg.norm(rot+a["body_quat_w"],axis=2)).max()),
        sole_m=float(np.abs(sole.min(1)-.001).max()),
        limit_rad=float(max(0,(lo-q).max(),(q-hi).max())), unsupported=float((~supported).mean()),
        inverted=int(np.any(human.point("head")[:,2] <= human.point("pelvis")[:,2])),
        short=int(n < 501))
    trajectory = sha(b"".join(a[k].tobytes() for k in ("root_pos_w","root_quat_w","joint_pos")))
    return metrics, trajectory


def convert(row):
    t = time.monotonic()
    stem = Path(row["name"]).stem
    with zipfile.ZipFile(ZIP) as z, tempfile.TemporaryDirectory() as tmp:
        raw = z.read(row["path"])
        path = Path(tmp)/row["name"]
        path.write_bytes(raw)
        motion = load_bvh(path, up_axis="y")
    start, stop = row["start"], row["stop"]
    if abs(motion.fps-60) > .002 or not 0 <= start < stop <= motion.num_frames:
        raise ValueError(row["name"])
    motion.fps = 60.
    duration = (stop-start-1)/60
    human, _, _ = resample_human_clip(motion, start_s=start/60, duration_s=duration,
                                      speed=1, ease_s=0, target_fps=50)
    if human.num_frames != round(duration*50)+1:
        raise ValueError("frame count")
    robot, ik, q, root, quat, soles = project(human)
    src = dict(row, frames=motion.num_frames, sha256=sha(raw), steps=len(q)-1)
    path = BASE/"stage"/(stem+".npz")
    if path.exists():
        raise FileExistsError(path)
    export_supermimic_npz(path,robot,root_pos=root,root_quat_wxyz=quat,joint_pos=q,
                          contact=soles+root[:,2:3] <= .004,fps=50,
                          metadata={"retargeter":"MOZI projected direction IK v1","source":src})
    metrics, trajectory = quality(path,human,robot,ik)
    reasons = reject(metrics)
    dest = BASE/("reject" if reasons else row["split"])/path.name
    if dest.exists():
        raise FileExistsError(dest)
    path.rename(dest)
    result = dict(src, metrics=metrics, reject=reasons, trajectory=trajectory,
                  npz=file_sha(dest), bytes=dest.stat().st_size)
    print(stem, len(q), round(time.monotonic()-t,3), reasons or "PASS", flush=True)
    return result


def write(name, records):
    with (BASE/name).open("xb") as f:
        f.write(encode(records))


def prepare(mode, workers):
    if file_sha(ZIP) != ARCHIVE:
        raise ValueError("100STYLE source changed")
    with zipfile.ZipFile(ZIP) as z:
        rows = catalog(z)
    sample = [r for r in rows if r["pilot"]]
    if mode == "pilot":
        BASE.mkdir()
        for sub in ("stage","train","test","reject"):
            (BASE/sub).mkdir()
        with ProcessPoolExecutor(workers) as pool:
            records = list(pool.map(convert, sample))
        write("pilot.json", records)
        return
    records = json.loads((BASE/"pilot.json").read_bytes())
    if ([{k:r[k] for k in sample[0]} for r in records] != sample
            or sum(not r["reject"] for r in records) < 30):
        raise ValueError("pilot gate")
    if mode == "full":
        (BASE/"full.started").touch(exist_ok=False)
        with ProcessPoolExecutor(workers) as pool:
            records.extend(pool.map(convert, [r for r in rows if not r["pilot"]]))
        write("inventory.json", sorted(records, key=lambda r:r["name"]))
    records = json.loads((BASE/"inventory.json").read_bytes())
    if ([{k:r[k] for k in rows[0]} for r in records] != sorted(rows, key=lambda r:r["name"])
            or [r for r in records if r["pilot"]] != sorted(
                json.loads((BASE/"pilot.json").read_bytes()),key=lambda r:r["name"])):
        raise ValueError("catalog mismatch")
    locks = manifests(records)
    for sub in ("train","test","reject"):
        found = {p.name:file_sha(p) for p in (BASE/sub).iterdir()}
        expected = {Path(r["name"]).stem+".npz":r["npz"] for r in records
                    if ("reject" if r["reject"] else r["split"]) == sub}
        if found != expected:
            raise ValueError(sub)
    for split, entries in locks.items():
        name = split+".json"
        if mode in ("full","finalize"):
            write(name, entries)
        if (BASE/name).read_bytes() != encode(entries):
            raise ValueError(name)
        print(split, len(entries), file_sha(BASE/name))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["pilot","full","finalize","verify"])
    cli.add_argument("--workers", type=int, default=16)
    args = cli.parse_args()
    prepare(args.mode, args.workers)
