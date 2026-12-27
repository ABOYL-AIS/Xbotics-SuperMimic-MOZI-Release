"""Verify the training and held-out libraries, including provenance below the NPZ container."""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import onnx

ARRAYS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
POLICY = "38b3fe2a3b79d6835bead11407aa747df81925229a9db48e21559b5a885fa9ca"
TRAIN = "d122696b527c212f2b7db466ab51d190dd9e5f1d6520d22d6863cd13b6e75589"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def inventory(config, refs, archive, expected):
    clips = {r["id"]: r for r in config["clips"]}
    paths = sorted(refs.glob("*.npz"))
    if {p.stem for p in paths} != clips.keys() or clips.keys() != expected.keys():
        raise ValueError("Unexpected library membership")
    library, rows = hashlib.sha256(), []
    for p in paths:
        clip = clips[p.stem]
        digest = sha(p.read_bytes())
        if digest != expected[p.stem]:
            raise ValueError(f"{p.name}: reference hash mismatch")
        library.update(p.name.encode())
        library.update(bytes.fromhex(digest))
        with np.load(p, allow_pickle=False) as f:
            if json.loads(str(f["metadata"]))["source"] != clip:
                raise ValueError(f"{p.name}: source metadata mismatch")
            trajectory = hashlib.sha256()
            for n in ARRAYS:
                a = np.ascontiguousarray(np.asarray_chkfinite(f[n]))
                if a.shape[0] != 201:
                    raise ValueError(f"{p.name}: incomplete reference")
                trajectory.update(n.encode() + a.dtype.str.encode() + str(a.shape).encode() + a.tobytes())
        source = clip["source"]
        subject = re.fullmatch(r".+_subject(\d+)\.bvh", source).group(1)
        rows.append(dict(clip=p.stem, source=source, subject=subject,
                         first_frame=clip["first_frame"], source_seconds=clip["source_seconds"],
                         raw_bvh_sha256=sha(archive.read(source)), npz_sha256=digest,
                         trajectory_sha256=trajectory.hexdigest()))
    return library.hexdigest(), rows


def compare_embedded(model, train):
    baked = {t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer if t.name.startswith("_")}
    diffs = {}
    for key in ARRAYS:
        parts = []
        for p in sorted(train.glob("*.npz")):
            with np.load(p, allow_pickle=False) as f:
                parts.append(f[key])
        raw = np.concatenate(parts)
        buf = baked["_" + key]
        np.testing.assert_allclose(buf, raw, rtol=0, atol=1e-7 if key == "body_quat_w" else 0)
        diffs[key] = float(np.abs(buf - raw).max())
    return diffs


def verify(repo, archive, train, held, policy, dest):
    load = lambda p: json.loads(p.read_text())
    lock = load(repo / "configs/stage4-lock.json")
    base, test = (load(repo / f"configs/{name}.json") for name in ("stage1", "stage4"))
    if (sha(policy.read_bytes()) != POLICY or base["evaluation"] != test["evaluation"]
            or sha((repo / "configs/stage4.json").read_bytes()) != lock["config_sha256"]
            or sha(archive.read_bytes()) != base["archive_sha256"] or base["archive_sha256"] != test["archive_sha256"]):
        raise ValueError("Frozen policy, source archive, config or evaluation rules changed")
    with zipfile.ZipFile(archive) as z:
        quality = load(repo / "eval/records/stage1-fdc2717/quality.json")
        old_digest, old = inventory(base, train, z, {r["clip"]: r["sha256"] for r in quality})
        new_digest, new = inventory(test, held, z, lock["npz_sha256"])
    overlap = {field: sorted({r[field] for r in old} & {r[field] for r in new})
               for field in ("source", "subject", "raw_bvh_sha256", "npz_sha256", "trajectory_sha256")}
    model = onnx.load(policy)
    meta = {p.key: p.value for p in model.metadata_props}
    if any(overlap.values()) or old_digest != TRAIN or meta["motion_sha256"] != TRAIN or new_digest == TRAIN:
        raise ValueError("Overlapping references or training library mismatch")
    if new_digest != lock["library_sha256"]:
        raise ValueError("Held-out library digest mismatch")
    diffs = compare_embedded(model, train)
    report = dict(policy_sha256=POLICY, archive_sha256=test["archive_sha256"],
                  training_sha256=old_digest, heldout_sha256=new_digest, training=old, heldout=new,
                  overlap=overlap, training_npz_vs_baked_max_abs=diffs)
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
