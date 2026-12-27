"""Build the E2 motion library once. Recompute the split before training and evaluation."""
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from retarget_stage1 import load_bvh, load_moziv1_model, retarget
from stage4_split import ARRAYS, sha

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ["LAB_DATA_ROOT"]) / "xbotics-supermimic"
RUNS = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic"
OUT = RUNS / "e2"
BASE = DATA / "stage1-fdc2717"
REFS = OUT / "refs"
ARCHIVE = DATA / "lafan1/reference.zip"
RECORDS = REPO / "eval/records"


def load(p):
    return json.loads(p.read_text())


def build_clip(c):
    with zipfile.ZipFile(ARCHIVE) as z, tempfile.TemporaryDirectory() as d:
        p = Path(d) / c["source"]
        p.write_bytes(z.read(c["source"]))
        motion = load_bvh(p, up_axis="y")
        assert c["first_frame"] / motion.fps + c["source_seconds"] <= motion.duration
        return retarget(motion, c, load_moziv1_model(), REFS, max_nfev=400)


def inventory(folder, clips, archive, video=False):
    robot = load_moziv1_model()
    lo, hi = robot.joint_limits.T
    rows, library = [], hashlib.sha256()
    assert len(set(c["id"] for c in clips)) == len(clips)
    assert {p.stem for p in folder.glob("*.npz")} == {c["id"] for c in clips}
    for c in sorted(clips, key=lambda c: c["id"]):
        path = folder / (c["id"] + ".npz")
        source = c["source"]
        if video:
            source_sha = sha((DATA / "wp1-video" / (str(c["asset"]) + ".mp4")).read_bytes())
            assert source_sha == c["sha256"]
            subject = None
        else:
            source_sha = sha(archive.read(source))
            subject = int(re.fullmatch(r".+_subject(\d+)\.bvh", source)[1])
        digest = sha(path.read_bytes())
        library.update(path.name.encode() + bytes.fromhex(digest))
        trajectory = hashlib.sha256()
        with np.load(path, allow_pickle=False) as f:
            assert json.loads(str(f["metadata"]))["source"] == c
            assert list(f["joint_names"]) == list(robot.joint_names)
            q = f["joint_pos"]
            assert q.shape == (201, 19)
            violations = int(np.count_nonzero((q < lo) | (q > hi)))
            assert violations == 0, path.name
            for name in ARRAYS:
                a = np.ascontiguousarray(np.asarray_chkfinite(f[name]))
                assert len(a) == 201
                trajectory.update(name.encode() + a.dtype.str.encode() + str(a.shape).encode() + a.tobytes())
        rows.append(dict(clip=c["id"], source=source, subject=subject, bvh=None if video else source,
                         source_sha256=source_sha, npz_sha256=digest, trajectory_sha256=trajectory.hexdigest(),
                         hard_limit_violations=violations))
    return dict(sha256=library.hexdigest(), clips=rows)


def main(mode, phase="e2"):
    base, held, video, plan = (load(REPO / f"configs/{n}.json") for n in ("stage1", "stage4", "wp1", phase))
    extra = plan["extra"]
    prior = []
    if phase == "e3":
        prior = load(REPO / "configs/e2.json")["extra"]
        extra = prior + extra
    assert len(base["clips"]) == 5 and 15 <= len(extra) <= 25
    assert sha(ARCHIVE.read_bytes()) == base["archive_sha256"] == held["archive_sha256"]
    for c in base["clips"] + extra:
        assert re.fullmatch(r"[A-Za-z0-9]+_subject[125]\.bvh", c["source"])
        assert re.fullmatch(r"[a-z0-9_]+", c["id"])
    if mode == "build":
        REFS.mkdir()
        for c in base["clips"] + prior:
            source = RUNS / "e2/refs" if prior else BASE
            shutil.copyfile(source / (c["id"] + ".npz"), REFS / (c["id"] + ".npz"))
        with ProcessPoolExecutor(6) as pool:
            frozen = "e2" if prior else "stage1-fdc2717"
            quality = load(RECORDS / frozen / "quality.json") + list(pool.map(build_clip, plan["extra"]))
        (OUT / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    with zipfile.ZipFile(ARCHIVE) as z:
        groups = dict(train=inventory(REFS, base["clips"] + extra, z),
                      base=inventory(BASE, base["clips"], z),
                      held=inventory(RUNS / "stage4-1ae55bd/refs", held["clips"], z),
                      video=inventory(RUNS / "wp1-009d456/refs", video["clips"], z, True))
    for group, tag, cfg in [("base", "stage2-2bc2d70", "stage1"), ("held", "stage4-1ae55bd", "stage4"),
                            ("video", "wp1-009d456", "wp1")]:
        ref = load(RECORDS / tag / "paired.json")
        assert groups[group]["sha256"] == ref["library_sha256"]
        assert sha((REPO / f"configs/{cfg}.json").read_bytes()) == ref["config_sha256"]
    train = groups["train"]["clips"]
    if prior:
        assert train[:23] == load(RECORDS / "e2/split.json")["train"]["clips"]
    assert train[:5] == groups["base"]["clips"]
    assert {r["subject"] for r in train} == {1, 2, 5}
    assert {r["subject"] for r in groups["held"]["clips"]} == {3, 4}
    assert len({r["trajectory_sha256"] for r in train}) == len(train)
    assert {q["clip"]: q["sha256"] for q in load(OUT / "quality.json")} == {
        r["clip"]: r["npz_sha256"] for r in train}
    overlap = {}
    for group in ("held", "video"):
        overlap[group] = {}
        for key in ("subject", "bvh", "source", "source_sha256", "npz_sha256", "trajectory_sha256"):
            common = {r[key] for r in train} & {r[key] for r in groups[group]["clips"]}
            assert not common
            overlap[group][key] = sorted(common)
    split = dict(**groups, overlap=overlap, archive_sha256=base["archive_sha256"],
                 video_subject_note="No LAFAN1 subject IDs or BVH for MP4. Human identity cannot be inferred.",
                 plan_sha256=sha((REPO / f"configs/{phase}.json").read_bytes()))
    path = OUT / "split.json"
    if mode == "build":
        with path.open("x") as f:
            json.dump(split, f, indent=2)
            f.write("\n")
    assert load(path) == split
    print(len(train), "clips", groups["train"]["sha256"], "split", sha(path.read_bytes()))


if __name__ == "__main__":
    phase = sys.argv[2] if len(sys.argv) == 3 else "e2"
    assert __debug__ and sys.argv[1] in ("build", "check") and phase in ("e2", "e3")
    OUT = RUNS / phase
    REFS = OUT / "refs"
    main(sys.argv[1], phase)
