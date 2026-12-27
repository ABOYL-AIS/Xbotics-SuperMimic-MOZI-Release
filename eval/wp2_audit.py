"""Hash each of the six reference arrays separately, and verify the archived V1 replays."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from stage4_split import ARRAYS


def array_hashes(folder):
    hashes = {}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as raw:
            hashes[path.stem] = {key: hashlib.sha256(raw[key].tobytes(order="C")).hexdigest()
                                 for key in ARRAYS}
    return hashes


def audit(training, holdout, out):
    train, held = array_hashes(training), array_hashes(holdout)
    if len(train) != 10 or len(held) != 4:
        raise ValueError("Incomplete library")
    overlaps = {k: sorted({v[k] for v in train.values()} & {v[k] for v in held.values()})
                for k in ARRAYS}
    if any(overlaps.values()):
        raise ValueError("Duplicate motion array")
    replay = {}
    records = Path(__file__).parent / "records"
    for suite, source in (("base", "stage2-2bc2d70"), ("held", "stage4-1ae55bd")):
        for name in ("frames.csv.gz", "errors.csv.gz", "contacts.csv.gz"):
            path = Path("v1") / suite / name
            payload = gzip.decompress((out / path).read_bytes())
            if payload != gzip.decompress((records / source / name).read_bytes()):
                raise ValueError(f"V1 replay mismatch: {path}")
            replay[str(path)] = hashlib.sha256(payload).hexdigest()
    report = dict(array_digest="SHA-256 (C-order bytes)", train=train, held=held,
                  overlap=overlaps, v1_replay_uncompressed_sha256=replay)
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
