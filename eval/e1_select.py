"""Score only the frozen five base clips. This entry point takes no test-data paths."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from tools.sim2sim import SuperMimicOnnxBundle

from e1_player import contract, players
from e1_rules import ARMS, SEEDS, STEPS, choose
from stage1_tracking import replay
from stage2_pair import CONFIG_SHA, LIBRARY_SHA, sha
from stage4_split import compare_embedded


class Endpoints:
    def writerow(self, row):
        self.xy = np.array(row[5:7])


def score(run, arm, step, base, cfg, *, training=None, training_sha=LIBRARY_SHA):
    ck = run / "train/checkpoints" / f"iter{step}"
    path = ck / "policy.onnx"
    digest = sha(path)
    assert digest + "  policy.onnx" in (ck / "sha256.txt").read_text().splitlines()
    compare_embedded(onnx.load(path), base if training is None else training)
    for entry in cfg["clips"]:
        clip = entry["id"]
        b = SuperMimicOnnxBundle(path, motion_npz=base / (clip + ".npz"))
        contract(b, arm)
        assert b.meta["motion_sha256"] == training_sha
        target = b.motion["body_pos_w"][:, b.anchor_body_idx, :2].astype(float)
        net = target[-1] - target[0]
        axis = net / max(np.linalg.norm(net), 1e-12)
        for delay in cfg["evaluation"]["delay_ms"]:
            end = Endpoints()
            trial = replay(b, delay, b.motion, clip, cfg["evaluation"], end)
            yield dict(step=step, sha256=digest, **trial, progress_cm=100*(end.xy-target[0]) @ axis)


def main(arm, seed, config, base, run, out):
    assert arm in ARMS and seed in SEEDS and sha(config) == CONFIG_SHA
    manifest = (run / "git_commit.txt").read_text().splitlines()
    assert f"arm={arm} seed={seed} init=scratch" in manifest
    cfg = json.loads(config.read_text())
    rows = []
    out.mkdir()
    with players(arm):
        for step in STEPS:
            rows.extend(score(run, arm, step, base, cfg))
    with (out / "base.csv").open("x") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    result = dict(arm=arm, seed=seed, run=run.name, base_sha256=sha(out / "base.csv"), **choose(rows))
    with (out / "selection.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(arm, seed, result["selected"])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *map(Path, sys.argv[3:]))
