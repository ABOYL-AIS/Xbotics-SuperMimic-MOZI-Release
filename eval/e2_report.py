"""Export compact E2 evidence or verify it offline using only Python's standard library."""
import gzip
import hashlib
import json
import math
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

from e1_evidence import SUITES, endpoints, members, validate
from e1_report import digest, read, suite_rows, write
from e1_rules import SLOW, choose
from e6_rules import KEYS, OLD, PRIORITY, precision

REPO = Path(__file__).resolve().parents[1]
RECORDS = REPO / "eval/records/e2"
PLAN = json.loads((REPO / "configs/e2.json").read_text())
FOCUS = ("h02_walk", "h03_dance", "h04_run")
TABLES = ("trials.csv", "summary.csv", "held.csv")


def load(path):
    return json.loads(path.read_text())


def reductions(folder):
    # Keep ten 20-step sums per trial and the exact indices crossing either fall threshold.
    trials = defaultdict(list)
    for r in read(folder / "errors.csv.gz"):
        seq = trials[r["clip"], int(r["delay_ms"]), r["backend"]]
        assert int(r["step"]) == len(seq) + 1
        seq.append(tuple(float(r[k]) for k in ("joint_mse", "root_xy_sq", "root_z_sq", "height_m", "upright_cos")))
    rows = []
    for (clip, delay, backend), seq in trials.items():
        assert len(seq) == 200
        rows.append(dict(clip=clip, delay=delay, backend=backend,
                         sums=[[math.fsum(t[j] for t in seq[i:i+20]) for j in range(3)]
                               for i in range(0, 200, 20)],
                         falls=[i for i, t in enumerate(seq, 1) if t[3] < .12 or t[4] < .5]))
    return rows


def steps_for(phase, key):
    if phase in ("e4", "e5", "e7"):
        arm = key.split("-")[0]
        budget = load(REPO / f"configs/{phase}.json")["arms"][arm]["iterations"]
        return list(range(1000, budget+1, 1000))
    return PLAN["steps"]


def pack(root, dest):
    src = root / "evaluation"
    keys = load(root / "matrix.json")["keys"]
    data = {n: endpoints(src / n) if n.endswith(".gz") else (src / n).read_text() for n in members(keys)}
    data["reductions"] = {f"{k}/{s}": reductions(src / k / s) for k in keys for s in SUITES}
    data["checkpoints"] = {
        k: [(root / k / f"train/checkpoints/iter{step}/sha256.txt").read_text() for step in steps_for(root.name, k)]
        for k in keys
    }
    with (dest / "evidence.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    for name in ("matrix.json", "split.json", "quality.json"):
        shutil.copyfile(root / name, dest / name)


def verify_split(records, phase="e2"):
    split = load(records / "split.json")
    assert phase in ("e2", "e3")
    assert split["plan_sha256"] == digest(REPO / f"configs/{phase}.json")
    extra = PLAN["extra"]
    if phase == "e3":
        extra = extra + load(REPO / "configs/e3.json")["extra"]
        assert split["train"]["clips"][:23] == load(RECORDS / "split.json")["train"]["clips"]
    train = split["train"]["clips"]
    assert train[:5] == split["base"]["clips"] and len(train) == len(extra) + 5
    assert [(c["clip"], c["source"]) for c in train[5:]] == [
        (c["id"], c["source"]) for c in extra]
    assert len(split["held"]["clips"]) == 4 and len(split["video"]["clips"]) == 3
    assert all(c["subject"] is None and c["bvh"] is None for c in split["video"]["clips"])
    assert all(c["source"].endswith(f"_subject{c['subject']}.bvh") and c["source"] == c["bvh"]
               for c in train + split["held"]["clips"])
    assert {c["subject"] for c in train} == {1, 2, 5}
    assert {c["subject"] for c in split["held"]["clips"]} == {3, 4}
    assert len({c["trajectory_sha256"] for c in train}) == len(train)
    assert all(c["hard_limit_violations"] == 0 for c in train)
    quality = load(records / "quality.json")
    assert len(quality) == len(train) and all(c["frames"] == 201 and not c["hard_limit_violations"] for c in quality)
    assert {c["clip"]: c["npz_sha256"] for c in train} == {c["clip"]: c["sha256"] for c in quality}
    for group in ("train", *SUITES):
        h = hashlib.sha256()
        for c in split[group]["clips"]:
            h.update((c["clip"] + ".npz").encode() + bytes.fromhex(c["npz_sha256"]))
        assert h.hexdigest() == split[group]["sha256"]
        if group in SUITES:
            ref = load(REPO / "eval/records" / SUITES[group] / "paired.json")
            assert h.hexdigest() == ref["library_sha256"]
    for suite in ("held", "video"):
        for field in ("subject", "bvh", "source", "source_sha256", "npz_sha256", "trajectory_sha256"):
            assert not split["overlap"][suite][field]
            assert {c[field] for c in train}.isdisjoint(c[field] for c in split[suite]["clips"])
    return split["train"]["sha256"]


def verify_trials(rows, stats):
    by_trial = {(t["clip"], t["delay"], t["backend"]): t for t in stats}
    assert len(by_trial) == len(stats) == 2 * len(rows)
    for r in rows:
        for bk in ("mj", "mx"):
            stats = by_trial.pop((r["clip"], r["delay"], bk))
            assert len(stats["sums"]) == 10
            q, xy, z = [math.fsum(col) / 200 for col in zip(*stats["sums"], strict=True)]
            assert math.isclose(math.sqrt(q), r[bk+"_joint_rmse_rad"], rel_tol=0, abs_tol=1e-10)
            assert math.isclose(math.sqrt(xy + z), r[bk+"_root_rmse_m"], rel_tol=0, abs_tol=1e-10)
            falls = stats["falls"]
            assert all(1 <= i <= 200 for i in falls)
            assert r[bk+"_first_fall_s"] == (min(falls)*.02 if falls else None)


def tables(records, dest, phase="e2"):
    matrix = load(records / "matrix.json")
    assert matrix["split_sha256"] == digest(records / "split.json")
    training_sha = verify_split(records, "e3" if phase in ("e4", "e5", "e6", "reselect", "e7") else phase)
    keys = matrix["keys"]
    new_rule = phase in ("e6", "reselect", "e7")
    if new_rule:
        if phase == "e7":
            assert keys == ["PGA-42", "PGA-123", "PGAH-42", "PGAH-123"]
        else:
            assert keys == (KEYS if phase == "e6" else OLD)
        assert digest(records / "split.json") == digest(REPO / "eval/records/e3/split.json")
    elif phase in ("e4", "e5"):
        expected = ("Y", "YL") if phase == "e4" else ("P", "PG")
        assert keys == [f"{a}-{seed}" for a in expected for seed in (42, 123)]
        assert digest(records / "split.json") == digest(REPO / "eval/records/e3/split.json")
    elif phase == "e3":
        assert keys == ["C-42", "C-123", "H-42", "H-123"]
    else:
        assert keys == (["C-42", "C-123", "A-42", "A-123"] if len(matrix["cards"]) >= 4 else ["C-42", "C-123"])
    assert matrix["priority"] == (PRIORITY if new_rule else PLAN["priority"])
    steps = {k: steps_for(phase, k) for k in keys}
    assert PLAN["steps"] == list(range(1000, 10001, 1000))
    data = json.loads(gzip.decompress((records / "evidence.json.gz").read_bytes()))
    assert set(data) == set(members(keys)) | {"reductions", "checkpoints"}
    src = dest / "raw"
    for name in members(keys):  # only generated, allowlisted relative paths
        p = src / name
        p.parent.mkdir(parents=True, exist_ok=True)
        raw = data[name].encode()
        p.write_bytes(gzip.compress(raw) if name.endswith(".gz") else raw)
    for k in keys:
        validate(src, [k], steps[k])
    details, summary, held = [], [], []
    seal = ""
    for k in keys:
        folder = src / k
        selection = folder / "selection.json"
        seal += f"{digest(selection)}  {k}/selection.json\n"
        pick = load(selection)
        assert f"{pick['arm']}-{pick['seed']}" == k == pick["run"]
        assert pick["base_sha256"] == digest(folder / "base.csv") and pick["training_sha256"] == training_sha
        rank = (precision if new_rule else choose)(read(folder / "base.csv"), steps[k])
        assert rank["selected"] == pick["selected"] and rank["candidates"] == pick["candidates"]
        for t, raw in zip(rank["candidates"], data["checkpoints"][k], strict=True):
            hashes = {n: h for h, n in (line.split() for line in raw.splitlines())}
            assert set(hashes) == {"actor.pt", "critic.pt", "world_model.pt", "policy.onnx"}
            assert hashes["policy.onnx"] == t["sha256"]
        sel = pick["selected"]
        all_rows = []
        for suite in SUITES:
            rows = list(suite_rows(folder / suite, suite, sel, k, include_fall=True))
            verify_trials(rows, data["reductions"][f"{k}/{suite}"])
            all_rows.extend(rows)
        details.extend(all_rows)
        held.extend(r for r in all_rows if r["suite"] == "held" and r["clip"] in FOCUS)
        for suite in (*SUITES, "slow", "all"):
            group = [r for r in all_rows if suite == "all" or r["suite"] == suite or
                     (suite == "slow" and r["clip"] == SLOW)]
            summary.append(dict(key=k, suite=suite, step=sel["step"], n=len(group),
                                **{f: sum(t[f] for t in group) for f in
                                   ("both_survived", "both_success", "agree_survived", "agree_success")},
                                **{f: mean(t[f] for t in group) if suite == "slow" else ""
                                   for f in ("mj_cm", "mx_cm")}, policy_sha256=sel["sha256"]))
    assert seal == data["locked.sha256"] and len(held) == len(keys)*9
    for name, rows in zip(TABLES, (details, summary, held), strict=True):
        write(dest / name, rows)
    return digest(src / "locked.sha256")


def verify(records):
    manifest = dict(line.split("=", 1) for line in (records / "git_commit.txt").read_text().splitlines())
    for name in ("evidence.json.gz", "split.json", "matrix.json", "quality.json", "matrix.png", *TABLES):
        assert digest(records / name) == manifest[name]
    assert load(records / "matrix.json")["training"] == manifest["training"]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        assert tables(records, out) == manifest["locked.sha256"]
        for name in TABLES:
            assert digest(out / name) == digest(records / name)
    print("Verified split, rankings, seal, falls, RMSE, displacement and all three tables")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if len(sys.argv) == 1:
        verify(RECORDS)
    elif len(sys.argv) == 4 and sys.argv[1] == "export":
        root, dest = map(Path, sys.argv[2:])
        dest.mkdir()
        pack(root, dest)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            assert tables(dest, out) == digest(root / "evaluation/locked.sha256")
            for name in TABLES:
                shutil.copyfile(out / name, dest / name)
    else:
        sys.exit("Usage: e2_report.py [export E2_ROOT NEW_REPORT_DIR]")
