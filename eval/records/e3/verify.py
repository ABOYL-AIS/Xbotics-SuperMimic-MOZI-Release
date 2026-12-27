"""Stdlib verification; run from checkout with python3 -B eval/records/e3/verify.py."""
import csv
import gzip
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from statistics import mean

from heading import FOCUS, rows, yaw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from e1_report import digest, read, write
from e2_report import REPO, TABLES, load, pack, tables

EXTRA = ("heading.csv", "distribution.csv", "comparison.csv", "candidates.csv")


def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def probe(records, trace):
    result = load(records / "probe.json")
    assert result["delay_ms"] == 24 and result["iteration"] == 2000 and result["seed"] == 42
    assert result["config"]["source"] == "run2_subject1.bvh"
    assert math.isclose(result["mass_kg"], 1.111, abs_tol=1e-5)
    joint, root, falls = [], [], []
    with gzip.open(records / "probe.csv.gz", "rt") as f:
        for i, r in enumerate(csv.reader(f), 1):
            assert r[:3] == ["probe", "24", str(i)] and len(r) == 57
            t = [float(x) for x in r[3:]]
            x, y, z = t[2:5]
            a = yaw(t[8:12])
            assert all(math.isclose(b, c, abs_tol=1e-10)
                       for b, c in zip([x, y, a], trace[i-1], strict=True))
            if z < .12 or t[1] < .5:
                falls.append(i)
            root.append(math.dist(t[2:5], t[5:8])**2)
            joint.append(math.dist(t[16:35], t[35:54])**2/19)
    assert len(root) == 200 and result["first_fall_step"] == (min(falls) if falls else None)
    for k, errors in (("joint_rmse_rad", joint), ("root_position_rmse_m", root)):
        assert math.isclose(result[k], math.sqrt(mean(errors)), abs_tol=1e-7)
    return result


def regenerate(records, out):
    locks = load(REPO / "configs/e3-lock.json")
    for name, h in locks.items():
        assert digest(records / ("probe.json" if name == "probe/result.json" else name)) == h
    plan = load(REPO / "configs/e3.json")
    matrix = load(records / "matrix.json")
    assert plan["arms"] == ["C", "H"] and plan["seeds"] == [42, 123]
    assert plan["steps"] == list(range(1000, 10001, 1000))
    assert matrix["priority"] == plan["priority"] and len(set(matrix["cards"])) == len(matrix["cards"])
    seal = tables(records, out, "e3")
    candidates = []
    for key in matrix["keys"]:
        choice = load(out / "raw" / key / "selection.json")
        for candidate in choice["candidates"]:
            candidates.append(dict(key=key, selected=candidate == choice["selected"], **candidate))
    ledger = read(records / "ledger.csv")
    assert len(ledger) == 15
    for r in ledger:
        assert float(r["max_delta"]) <= 1e-7
        assert abs(float(r["old"])+float(r["extra"])-float(r["new"])) <= 2e-5
    for clip in ("02_slow_walk", "24_run_turn", "26_run_turn", "28_run_turn"):
        scores = {r["case"]: float(r["new"]) for r in ledger if r["clip"] == clip}
        assert scores["ideal"] > max(scores["no_xy"], scores["freeze"])

    old, new = (unpack(records / f"{phase}-roots.json.gz") for phase in ("e2", "e3"))
    assert old["refs"] == new["refs"] and old["distribution"] == new["distribution"]
    distribution = old["distribution"]
    assert len(distribution) == 31
    assert [r["clip"] for r in distribution[:29]] == [r["clip"] for r in load(records / "quality.json")]
    assert all(70 <= r["net_cm"] <= 90 for r in distribution[23:29])
    trial = probe(records, old["traces"]["e3/probe/probe/24/mj"])
    points = list(rows(old)) + list(rows(new))
    assert len(points) == 73
    compare = []
    for phase, path in (("e2", HERE.parent / "e2"), ("e3", out)):
        trials = read(path / "trials.csv")
        keys = ["C-42", "C-123"] if phase == "e2" else matrix["keys"]
        for key in keys:
            cases = [r for r in trials if r["key"] == key]
            assert len(cases) == 36
            for clip in FOCUS:
                tests = [r for r in cases if r["clip"] == clip]
                assert len(tests) == 3
                def count(field, seq):
                    return sum(r[field] == "True" for r in seq)
                line = dict(phase=phase, key=key, clip=clip, survived=count("both_survived", cases),
                            success=count("both_success", cases), passed=count("both_success", tests),
                            agree=count("agree_success", tests))
                for bk in ("mj", "mx"):
                    group = {r["delay"]: r for r in points if (r["phase"], r["key"], r["clip"], r["backend"])
                             == (phase, key, clip, bk)}
                    assert set(group) == {16, 24, 32}
                    for t in tests:
                        assert math.isclose(float(t[bk+"_cm"]), group[int(t["delay"])]["world_cm"], abs_tol=1e-7)
                    for field in ("body_cm", "world_cm", "aligned_cm", "yaw_mae_deg"):
                        line[bk+"_"+field] = round(mean(v[field] for v in group.values()), 6)
                compare.append(line)
    p = next(r for r in points if r["key"] == "probe")
    assert all(math.isclose(trial[k], p[k], abs_tol=1e-7) for k in ("target_cm", "world_cm"))
    for row in points:
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = round(v, 6)
    for name, items in zip(EXTRA, (points, distribution, compare, candidates), strict=True):
        write(out / name, items)
    return seal


def export(root):
    dest = root / "report"
    dest.mkdir()
    pack(root, dest)
    for name in ("ledger.csv", "e2-roots.json.gz", "e3-roots.json.gz"):
        shutil.copyfile(root / name, dest / name)
    shutil.copyfile(root / "probe/result.json", dest / "probe.json")
    (dest / "probe.csv.gz").write_bytes(gzip.compress((root / "probe/frames.csv").read_bytes(), mtime=0))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        assert regenerate(dest, out) == digest(root / "evaluation/locked.sha256")
        for name in TABLES + EXTRA:
            shutil.copyfile(out / name, dest / name)


def verify(folder):
    info = dict(t.split("=", 1) for t in (folder / "git_commit.txt").read_text().splitlines())
    for name in (*TABLES, *EXTRA, "evidence.json.gz", "matrix.json", "matrix.png", "split.json", "quality.json",
                 "ledger.csv", "probe.json", "probe.csv.gz", "e2-roots.json.gz", "e3-roots.json.gz"):
        assert digest(folder / name) == info[name], name
    assert info["training"] == load(folder / "matrix.json")["training"]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        assert regenerate(folder, out) == info["locked.sha256"]
        for name in TABLES + EXTRA:
            assert digest(out / name) == info[name], name
    print("Verified E3 probe, split, ledger, 40 candidates, lock, 144 pairs and 73 root traces")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Assertions required")
    if len(sys.argv) == 3 and sys.argv[1] == "export":
        export(Path(sys.argv[2]))
    else:
        verify(Path(sys.argv[1]) if len(sys.argv) == 2 else HERE)
