"""Lock on the archived base runs only. E5 remains read-only."""
import json
from pathlib import Path
import shutil
import sys

from e1_report import digest, read
from e6_rules import OLD, PRIORITY, precision
from e2_eval import REPO, evaluate


def main(root):
    old = root.parent / "e5"
    dest = root / "reselect"
    dest.mkdir()
    archive = REPO / "eval/records/e5"
    manifest = dict(x.split("=", 1) for x in (archive/"git_commit.txt").read_text().splitlines())
    assert digest(archive/"candidates.csv") == manifest["candidates.csv"]
    for name in ("split.json", "quality.json"):
        assert digest(old/name) == manifest[name]
        shutil.copyfile(old/name, dest/name)
    training_sha = json.loads((dest/"split.json").read_text())["train"]["sha256"]
    matrix = json.loads((old/"matrix.json").read_text())
    assert matrix["keys"] == OLD
    matrix["priority"] = PRIORITY
    (dest/"matrix.json").write_text(json.dumps(matrix, indent=2))
    base = read(archive/"candidates.csv")
    assert len(base) == 40
    for key in OLD:
        (dest/key).symlink_to(old/key, target_is_directory=True)
        folder = dest/"evaluation"/key
        folder.mkdir(parents=True)
        path = folder/"base.csv"
        shutil.copyfile(old/"evaluation"/key/"base.csv", path)
        ranking = precision(read(path), range(1000, 10001, 1000))
        for c, line in zip(ranking["candidates"], (r for r in base if r["key"] == key), strict=True):
            assert all(str(v) == line[k] for k, v in c.items() if k != "joint_rad")
            assert c["sha256"] == digest(old/key/f"train/checkpoints/iter{c['step']}/policy.onnx")
        arm, seed = key.split("-")
        result = dict(arm=arm, seed=int(seed), run=key, base_sha256=digest(path),
                      training_sha256=training_sha, **ranking)
        (folder/"selection.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(key, ranking["selected"])
    evaluate(dest, OLD)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
