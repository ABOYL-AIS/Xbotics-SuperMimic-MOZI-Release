"""Compare both policies with the exact Stage-2 and Stage-4 references."""
import argparse
import json
from pathlib import Path

import numpy as np

from stage2_pair import LIBRARY_SHA, POLICY_SHA, evaluate, load_bundles, sha
from stage4_split import ARRAYS
from stage4_summary import summarize


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("repo", "run", "results", "policy", "refs", "scene"):
        cli.add_argument(field, type=Path)
    cli.add_argument("version", choices=("v1", "v2", "h8", "h16"))
    cli.add_argument("suite", choices=("base", "held"))
    args = cli.parse_args()
    base = args.suite == "base"
    records = args.repo / "eval/records"
    original = records / ("stage2-2bc2d70" if base else "stage4-1ae55bd")
    archived = json.loads((original / "paired.json").read_text())
    args.out = args.results / args.version / args.suite
    args.config = args.repo / "configs" / ("stage1.json" if base else "stage4.json")
    args.oracle = args.out / "mj_oracle/frames.csv.gz"
    args.tracking_report = args.out / "mj_oracle/tracking.json"
    args.policy_sha256 = POLICY_SHA
    train_sha = LIBRARY_SHA
    if args.version in ("h8", "h16"):
        # WP4 uses the original five-clip library and a predeclared step.
        checkpoint = args.run / "train/checkpoints/iter2048"
        if args.policy != checkpoint / "policy.onnx":
            raise ValueError("Expected the fixed WP4 snapshot")
        args.policy_sha256 = next(line.split()[0] for line in
                                  (checkpoint / "sha256.txt").read_text().splitlines()
                                  if line.split()[1] == "policy.onnx")
    if args.version == "v2":
        selection = json.loads((args.results / "selection.json").read_text())
        args.policy_sha256 = selection["hashes"]["policy.onnx"]
        train_sha = json.loads((args.run / "split.json").read_text())["training_sha256"]
    if sha(args.policy) != args.policy_sha256 or sha(args.config) != archived["config_sha256"]:
        raise ValueError("Unexpected policy or test config")
    config = json.loads(args.config.read_text())
    quality = json.loads((records / ("stage1-fdc2717/quality.json" if base else
                                     "stage4-1ae55bd/refs/quality.json")).read_text())
    rules, bundles = load_bundles(args, config, quality, train_sha)
    for clip, bundle in bundles.items():
        with np.load(args.refs / (clip + ".npz"), allow_pickle=False) as ref:
            for key in ARRAYS:
                np.testing.assert_array_equal(bundle.motion[key], ref[key])
    gate = "03_left_turn" if base else "h01_walk_pose"
    evaluate(args, rules, bundles, gate, archived["library_sha256"])
    (args.out / "refs").symlink_to(args.refs, target_is_directory=True)
    summarize(args.out)


if __name__ == "__main__":
    main()
