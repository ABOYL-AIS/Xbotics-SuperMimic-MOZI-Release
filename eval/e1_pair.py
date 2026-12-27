"""Use the original gates and reference hashes for all three archived suites."""
import hashlib
import json
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
import stage1_tracking
from e1_player import contract, players

import numpy as np

from stage2_pair import LIBRARY_SHA, POLICY_SHA, evaluate, load_bundles, sha
from stage4_split import ARRAYS
from stage4_summary import summarize


def paired(arm, *, training_sha=LIBRARY_SHA, paths=None):
    repo, out, run, base, held, video = map(Path, sys.argv[1:] if paths is None else paths)
    lock = json.loads((out / "selection.json").read_text())
    assert lock["arm"] == arm and lock["run"] == run.name
    assert lock["base_sha256"] == sha(out / "base.csv")
    pick = lock["selected"]
    policy = run / "train/checkpoints" / f"iter{pick['step']}/policy.onnx"
    assert sha(policy) == pick["sha256"]
    records = repo / "eval/records"
    for suite, cfg, refs, archive in (
        ("base", "stage1", base, "stage2-2bc2d70"),
        ("held", "stage4", held, "stage4-1ae55bd"),
        ("video", "wp1", video, "wp1-009d456"),
    ):
        dest = out / suite
        args = Namespace(out=dest, refs=refs, policy=policy, policy_sha256=pick["sha256"],
                         config=repo / f"configs/{cfg}.json", scene=dest / "scene",
                         oracle=dest / "mj_oracle/frames.csv.gz",
                         tracking_report=dest / "mj_oracle/tracking.json")
        ref = json.loads((records / archive / "paired.json").read_text())
        assert sha(args.config) == ref["config_sha256"] and ref["policy_sha256"] == POLICY_SHA
        cfg = json.loads(args.config.read_text())
        folder = records / ("stage1-fdc2717" if suite == "base" else archive + "/refs")
        quality = json.loads((folder / "quality.json").read_text())
        rules, bundles = load_bundles(args, cfg, quality, training_digest=training_sha)
        for bundle in bundles.values():
            contract(bundle, arm)
        with patch.object(sys, "argv", ["stage1_tracking", *map(str, (args.config, policy, refs, dest / "mj_oracle"))]):
            stage1_tracking.main()
        digest = hashlib.sha256()
        for clip, bundle in sorted(bundles.items()):
            p = refs / (clip + ".npz")
            digest.update(p.name.encode() + bytes.fromhex(sha(p)))
            with np.load(p, allow_pickle=False) as f:
                for key in ARRAYS:
                    np.testing.assert_array_equal(bundle.motion[key], f[key])
        assert digest.hexdigest() == ref["library_sha256"] and rules == ref["rules"]
        targets = {n: b.motion["body_pos_w"][[0, -1], b.anchor_body_idx, :2].tolist()
                   for n, b in bundles.items()}
        (dest / "targets.json").write_text(json.dumps(targets, indent=2)+"\n")
        gate = "03_left_turn" if suite == "base" else cfg["clips"][0]["id"]
        args.scene.mkdir()
        evaluate(args, rules, bundles, gate, ref["library_sha256"])
        (dest / "refs").symlink_to(refs, target_is_directory=True)
        summarize(dest)
        print(suite, "verified")


if __name__ == "__main__":
    arm = sys.argv.pop(1)
    with players(arm):
        paired(arm)
