"""Check each archived export against the frozen deployment contract and motion buffers."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx

from stage3_actor import MOTION_BUFFERS, ORIGIN_SHA


def inspect(path):
    model = onnx.load(path)
    arrays = {t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer}
    del model.graph.initializer[:]
    meta = {p.key: p.value for p in model.metadata_props if p.key != "run_name"}
    return model.graph, arrays, meta


def verify(origin, run, velocity=None):
    if hashlib.sha256(origin.read_bytes()).hexdigest() != ORIGIN_SHA:
        raise ValueError("Unexpected reference policy")
    graph, tensors, contract = inspect(origin)
    report = {"frozen_onnx_sha256": ORIGIN_SHA, "snapshots": {}}
    checks = [(run, "warm", 0), (run, "warm", 256), (run, "tune", 256), (run, "tune", 512)]
    if velocity is not None:
        checks.append((velocity, "tune", 256))
    for root, phase, step in checks:
        label = f"{phase}/checkpoints/iter{step:04d}"
        folder = root / label
        if root == velocity:
            label = "velocity/" + label
        hashes = {}
        for line in (folder / "sha256.txt").read_text().splitlines():
            expected, name = line.split()
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"{label}: {name} digest mismatch")
            hashes[name] = expected
        if set(hashes) != {"actor.pt", "critic.pt", "world_model.pt", "policy.onnx"}:
            raise ValueError(f"{label}: incomplete checkpoint")
        g, weights, meta = inspect(folder / "policy.onnx")
        if g != graph or meta != contract or weights.keys() != tensors.keys():
            raise ValueError(f"{label}: deployment contract/graph changed")
        changed = sorted(n for n in tensors if not np.array_equal(tensors[n], weights[n]))
        allowed = {n for n in tensors if n.startswith(("actor.encoder.", "actor.decoder.",
                                                        "actor.history_encoder."))}
        if MOTION_BUFFERS - weights.keys() or set(changed) - allowed:
            raise ValueError(f"{label}: motion or normalization changed")
        if bool(changed) != (phase == "tune"):
            raise ValueError(f"{label}: unexpected actor update")
        report["snapshots"][label] = {"sha256": hashes, "changed_initializers": changed}
    dest = "snapshots_all.json" if velocity is not None else "snapshots.json"
    (run / dest).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
