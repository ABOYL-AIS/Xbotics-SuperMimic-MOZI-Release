"""One isolated, fixed-budget single-motion test. No checkpoint search."""
import csv
import json
import os
import signal
import time
import zipfile

import numpy as np

import e2_library as lib
from e2_matrix import REPO, SETTINGS, idle, processes, read, sha, space, train

ROOT = lib.RUNS / "e3/probe"
CLIP = dict(lib.load(REPO / "configs/e2.json")["extra"][13], id="probe", root_scale=.135)


def evaluate():
    from stage1_tracking import replay
    from tools.sim2sim import SuperMimicOnnxBundle
    from rl.tasks.supermimic import robot
    import mujoco

    ck = ROOT / "C-42/train/checkpoints/iter2000"
    path = ck / "policy.onnx"
    assert f"{sha(path)}  policy.onnx" in (ck / "sha256.txt").read_text().splitlines()
    b = SuperMimicOnnxBundle(path, motion_npz=ROOT / "refs/probe.npz")
    rules = lib.load(REPO / "configs/stage1.json")["evaluation"]
    with (ROOT / "frames.csv").open("x") as f:
        trial = replay(b, 24, b.motion, "probe", rules, csv.writer(f))
    p = b.motion["body_pos_w"][:, 0, :2].astype(float)
    xy = np.loadtxt(ROOT / "frames.csv", delimiter=",", usecols=(5, 6))
    net = p[-1] - p[0]
    trial.update(policy=sha(path), target_cm=100*np.linalg.norm(net),
                 world_cm=100*(xy[-1]-p[0]) @ net/np.linalg.norm(net),
                 mass_kg=float(mujoco.MjModel.from_xml_path(str(robot.XML)).body_mass.sum()),
                 config=CLIP, iteration=2000, seed=42)
    print(trial)
    (ROOT / "result.json").write_text(json.dumps(trial, indent=2, allow_nan=False))


if __name__ == "__main__":
    assert read("findmnt", "-T", "/", "-no", "OPTIONS").startswith("ro,")
    assert CLIP["source"] == "run2_subject1.bvh"
    assert sha(lib.ARCHIVE) == lib.load(REPO / "configs/stage1.json")["archive_sha256"]
    ROOT.mkdir()
    lib.REFS = ROOT / "refs"
    lib.REFS.mkdir()
    lib.build_clip(CLIP)
    with zipfile.ZipFile(lib.ARCHIVE) as z:
        inv = lib.inventory(lib.REFS, [CLIP], z)
    split = lib.load(REPO / "eval/records/e2/split.json")
    for group in ("video", "held"):
        for field in split["overlap"][group]:
            assert inv["clips"][0][field] not in {c[field] for c in split[group]["clips"]}
    (ROOT / "split.json").write_text(json.dumps(inv, indent=2))
    print(read("nvidia-smi"), read("df", "-h", "/", "."))
    space()
    card = next(i for i in read("nvidia-smi", "--query-gpu=index", "--format=csv,noheader").splitlines() if idle(i))
    settings = ["2000" if x == "10000" else x for x in SETTINGS]
    p = train("C-42", card, root=ROOT, settings=settings, split=sha(ROOT / "split.json"))
    try:
        start = time.monotonic()
        while p.poll() is None:
            space()
            assert time.monotonic() - start < 900 and set(processes(card)) <= {str(p.pid)}
            time.sleep(6)
        assert p.returncode == 0
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait()
        print(read("df", "-h", "/", "."))
    evaluate()
