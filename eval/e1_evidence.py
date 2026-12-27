"""Pack the data needed to reproduce the E1 tables without weights or simulators."""
import csv
import gzip
import io
import json
import math
import sys
import tempfile
from pathlib import Path

from e1_report import digest, matrix_tables, read
from e1_rules import ARMS, SEEDS, STEPS

SUITES = {"base": "stage2-2bc2d70", "held": "stage4-1ae55bd", "video": "wp1-009d456"}
KEYS = [f"{arm}-{seed}" for seed in SEEDS for arm in ARMS]


def members(keys=KEYS):
    yield "locked.sha256"
    for key in keys:
        yield f"{key}/base.csv"
        yield f"{key}/selection.json"
        for suite in SUITES:
            for name in ("paired.json", "targets.json", "frames.csv.gz"):
                yield f"{key}/{suite}/{name}"


def endpoints(path):
    stream = io.StringIO()
    fields = ["clip", "delay_ms", "backend", "step", "root_x", "root_y"]
    writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in read(path):
        if int(row["step"]) == 200:
            writer.writerow(row)
    return stream.getvalue()


def pack(src, dest, keys=KEYS):
    files = {name: endpoints(src / name) if name.endswith(".gz") else (src / name).read_text()
             for name in members(keys)}
    with dest.open("xb") as f:
        f.write(gzip.compress(json.dumps(files, separators=(",", ":")).encode(), mtime=0))


def validate(src, keys=KEYS, steps=STEPS):
    # Check the exact trial identities and thresholds against the frozen reference.
    for suite, archive in SUITES.items():
        ref = json.loads((Path(__file__).parent / "records" / archive / "paired.json").read_text())
        expected = {(t["clip"], t["delay_ms"]) for t in ref["trials"]}
        for key in keys:
            folder = src / key / suite
            pair = json.loads((folder / "paired.json").read_text())
            for field in ("rules", "config_sha256", "library_sha256", "verified_mj_frames"):
                assert pair[field] == ref[field], (key, suite, field)
            assert {(t["clip"], t["delay_ms"]) for t in pair["trials"]} == expected
            assert len(read(folder / "frames.csv.gz")) == 2 * len(expected)
            for trial in pair["trials"]:
                for backend in ("mj", "mx"):
                    t = trial[backend]
                    assert t["survived"] == (t["first_fall_s"] is None)
                    assert t["success"] == (t["survived"] and t["root_rmse_m"] <= .08
                                             and t["joint_rmse_rad"] <= .30)
            if suite == "base":
                rows = read(folder.parent / "base.csv")
                for step in steps:
                    assert {(r["clip"], int(r["delay_ms"])) for r in rows
                            if int(r["step"]) == step} == expected
                selected = json.loads((folder.parent / "selection.json").read_text())["selected"]
                replay = {(t["clip"], t["delay_ms"]): t["mj"] for t in pair["trials"]}
                for row in rows:
                    if int(row["step"]) != selected["step"]:
                        continue
                    t = replay[row["clip"], int(row["delay_ms"])]
                    assert all(row[f] == str(t[f]) for f in ("survived", "success"))
                    assert math.isclose(float(row["root_position_rmse_m"]), t["root_rmse_m"],
                                        abs_tol=1e-7, rel_tol=0)


def verify(records):
    if not __debug__:
        raise RuntimeError("Assertions are required")
    manifest = dict(line.split("=", 1) for line in (records / "git_commit.txt").read_text().splitlines())
    raw = records / "matrix.json.gz"
    assert digest(raw) == manifest["matrix_sha256"]
    files = json.loads(gzip.decompress(raw.read_bytes()))
    assert set(files) == set(members())
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for name in members():  # Never extract paths supplied by the input.
            dest = base / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = files[name].encode()
            dest.write_bytes(gzip.compress(data) if name.endswith(".gz") else data)
        assert digest(base / "locked.sha256") == manifest["locked_sha256"]
        validate(base)
        matrix_tables(base, base)
        for name in ("trials.csv", "summary.csv"):
            assert digest(base / name) == digest(records / name), name
    print("Verified 64 candidates, 8 locked selections and 288 pairs")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "pack":
        pack(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 1:
        verify(Path(__file__).parent / "records/e1")
    else:
        sys.exit("Usage: e1_evidence.py [pack EVAL_DIR NEW_MATRIX.json.gz]")
