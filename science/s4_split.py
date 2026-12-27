"""Build a disjoint action-name split from both LAFAN1 subject partitions."""
import hashlib
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
HELD = {"dance", "obstacles", "jumps"}


def split():
    out = {"train": [], "test": []}
    names = set()
    for part in out:
        for row in json.loads((HERE / "locks" / f"{part}.json").read_text()):
            name = row["name"]
            category = re.fullmatch(r"([a-zA-Z]+)\d+_subject\d\.bvh", name)[1]
            if name in names:
                raise ValueError("duplicate")
            names.add(name)
            target = "test" if category in HELD else "train"
            out[target].append(dict(row, source=row["file"], category=category,
                                    file=target + "/" + Path(row["file"]).name,
                                    split=target))
    for part, rows in out.items():
        rows.sort(key=lambda x: x["name"])
        content = json.dumps(rows, sort_keys=True, indent=2) + "\n"
        if content.encode() != (HERE / "s4locks" / f"{part}.json").read_bytes():
            raise ValueError("action lock mismatch")
    return out


def stage(base):
    dest = base / "s4/ua"
    dest.mkdir()
    for part, rows in split().items():
        (dest / part).mkdir()
        lock = f"{part}.json"
        (dest / lock).write_bytes((HERE / "s4locks" / lock).read_bytes())
        for row in rows:
            src = base / row["source"]
            if hashlib.sha256(src.read_bytes()).hexdigest() != row["npz"]:
                raise ValueError(src.name)
            (dest / row["file"]).symlink_to(src)
        print(part, len(rows), sum(r["steps"] for r in rows))


if __name__ == "__main__":
    stage(Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/sci-bench")
