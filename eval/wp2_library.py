"""Build and check the expanded library before starting any training process."""
import json
import shutil
import sys
import zipfile
from pathlib import Path

from stage4_split import TRAIN, inventory, sha


def read(path):
    return json.loads(path.read_text())


def main(repo, archive, base_refs, run):
    base = read(repo / "configs/stage1.json")
    extra = read(repo / "configs/wp2-extra.json")
    old = read(repo / "eval/records/stage4-1ae55bd/split.json")
    refs = run / "refs"
    added = read(refs / "quality.json")
    original = read(repo / "eval/records/stage1-fdc2717/quality.json")
    if sha(archive.read_bytes()) != old["archive_sha256"] or len(added) != 5:
        raise ValueError("Source or expansion changed")
    expected = {r["clip"]: r["sha256"] for r in original + added}
    for row in original:
        name = row["clip"] + ".npz"
        if (refs / name).exists():
            raise ValueError("Expansion shadows baseline")
        shutil.copyfile(base_refs / name, refs / name)
    with zipfile.ZipFile(archive) as z:
        digest, rows = inventory({"clips": base["clips"] + extra["clips"]}, refs, z, expected)
    if rows[:5] != old["training"] or old["training_sha256"] != TRAIN:
        raise ValueError("V1 references changed")
    if len(rows) != 10 or {r["subject"] for r in rows} != {"1", "2", "5"}:
        raise ValueError("Unexpected membership")
    overlap = {key: sorted({r[key] for r in rows} & {r[key] for r in old["heldout"]})
               for key in ("subject", "source", "raw_bvh_sha256", "npz_sha256", "trajectory_sha256")}
    if any(overlap.values()) or len({r["trajectory_sha256"] for r in rows}) != len(rows):
        raise ValueError("Holdout overlap or duplicate trajectory")
    proof = dict(training_sha256=digest, heldout_sha256=old["heldout_sha256"],
                 archive_sha256=old["archive_sha256"], training=rows, overlap=overlap)
    (run / "split.json").write_text(json.dumps(proof, indent=2) + "\n")
    (run / "quality.json").write_text(json.dumps(original + added, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
