"""Run the audited paired evaluator with external, source-disjoint motion references."""
import argparse
import json
from pathlib import Path

import numpy as np

from stage2_pair import POLICY_SHA, evaluate, load_bundles, sha
from stage4_split import ARRAYS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "policy", "refs", "out", "scene"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.records = args.repo / "eval/records"
    args.config = args.repo / "configs/stage4.json"
    args.policy_sha256 = POLICY_SHA
    args.oracle = args.out / "mj_oracle/frames.csv.gz"
    args.tracking_report = args.out / "mj_oracle/tracking.json"
    config = json.loads(args.config.read_text())
    lock = json.loads((args.repo / "configs/stage4-lock.json").read_text())
    split = json.loads((args.out / "split.json").read_text())
    if (sha(args.policy) != POLICY_SHA or lock["config_sha256"] != sha(args.config)
            or lock["library_sha256"] != split["heldout_sha256"] or any(split["overlap"].values())):
        raise ValueError("Held-out evaluation gate failed")
    quality = [{"clip": c["id"], "sha256": lock["npz_sha256"][c["id"]]} for c in config["clips"]]
    rules, bundles = load_bundles(args, config, quality)
    for clip, bundle in bundles.items():
        with np.load(args.refs / (clip + ".npz"), allow_pickle=False) as f:
            for n in ARRAYS:
                np.testing.assert_array_equal(bundle.motion[n], f[n])
    evaluate(args, rules, bundles, config["clips"][0]["id"], lock["library_sha256"])


if __name__ == "__main__":
    main()
