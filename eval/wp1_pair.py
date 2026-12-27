"""Check the new references against V1's baked training sequences before scoring."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx

from stage2_pair import CONFIG_SHA, LIBRARY_SHA, POLICY_SHA, dump, evaluate, load_bundles, sha
from stage4_split import ARRAYS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "policy", "refs", "out", "scene"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.records = args.repo / "eval/records"
    args.config = args.repo / "configs/wp1.json"
    args.policy_sha256 = POLICY_SHA
    args.oracle = args.out / "mj_oracle/frames.csv.gz"
    args.tracking_report = args.out / "mj_oracle/tracking.json"
    config = json.loads(args.config.read_text())
    training = args.repo / "configs/stage1.json"
    base = json.loads(training.read_text())
    lock = json.loads((args.repo / "configs/wp1-lock.json").read_text())
    poses = json.loads((args.out / "pose/pose.json").read_text())
    quality = json.loads((args.refs / "quality.json").read_text())
    if (sha(args.policy) != POLICY_SHA or sha(training) != CONFIG_SHA
            or config["evaluation"] != base["evaluation"] or sha(args.config) != lock["config_sha256"]
            or poses["models"] != lock["models"]
            or {r["clip"]: r["pose_sha256"] for r in poses["clips"]} != lock["poses"]
            or {r["clip"]: r["sha256"] for r in quality} != lock["references"]):
        raise ValueError("Frozen inputs changed")
    rules, bundles = load_bundles(args, config, quality)
    model = onnx.load(args.policy)
    baked = next(onnx.numpy_helper.to_array(t) for t in model.graph.initializer if t.name == "_joint_pos")
    baked = baked.reshape(len(base["clips"]), 201, 19)
    train_sources = sorted({c["source"] for c in base["clips"]})
    overlap = set(train_sources).intersection(c["source"] for c in config["clips"])
    digest, distances = hashlib.sha256(), {}
    for clip, bundle in sorted(bundles.items()):
        path = args.refs / (clip + ".npz")
        digest.update(path.name.encode() + bytes.fromhex(sha(path)))
        with np.load(path, allow_pickle=False) as f:
            for n in ARRAYS:
                np.testing.assert_array_equal(bundle.motion[n], f[n])
            distances[clip] = np.max(np.abs(baked - f["joint_pos"]), axis=(1, 2)).tolist()
    if overlap or min(min(d) for d in distances.values()) < 1e-6:
        raise ValueError("Training reference duplicated")
    dump(args.out / "split.json", dict(training_sha256=LIBRARY_SHA, training_sources=train_sources,
         training_order=sorted(c["id"] for c in base["clips"]), source_overlap=sorted(overlap),
         max_abs_joint_delta_rad_by_training_clip=distances, library_sha256=digest.hexdigest()))
    evaluate(args, rules, bundles, config["clips"][0]["id"], digest.hexdigest())


if __name__ == "__main__":
    main()
