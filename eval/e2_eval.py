"""Select all E2 policies on base only, seal decisions, then replay paired suites."""
import json
import os
from pathlib import Path
import subprocess
import sys

from e1_report import digest, write
from e1_rules import choose
from e6_rules import KEYS, OLD, precision

REPO = Path(__file__).resolve().parents[1]
BASE = Path(os.environ["LAB_DATA_ROOT"]) / "xbotics-supermimic/stage1-fdc2717"
PLAN = json.loads((REPO / "configs/e2.json").read_text())


def select(run, dest, training_sha):
    from e1_select import CONFIG_SHA, score
    cfg = REPO / "configs/stage1.json"
    assert digest(cfg) == CONFIG_SHA
    arm, seed = run.name.split("-")
    assert int(seed) in PLAN["seeds"]
    if run.parent.name in ("e4", "e5", "e6", "e7"):
        plan = json.loads((REPO / f"configs/{run.parent.name}.json").read_text())
        steps = list(range(1000, plan["arms"][arm]["iterations"]+1, 1000))
    else:
        assert arm in ("C", "A", "H")
        steps = PLAN["steps"]
    rows = []
    dest.mkdir()
    for step in steps:
        rows.extend(score(run, arm, step, BASE, json.loads(cfg.read_text()),
                          training=run.parent / "refs", training_sha=training_sha))
        print(run.name, step, "base verified")
    write(dest / "base.csv", rows)
    rank = precision if run.parent.name in ("e6", "e7") else choose
    result = dict(arm=arm, seed=int(seed), run=run.name, base_sha256=digest(dest / "base.csv"),
                  training_sha256=training_sha, **rank(rows, steps))
    if run.parent.name == "e7":
        short = [step for step in steps if step <= plan["cutoff"]]
        result["cutoff_selected"] = precision([r for r in rows if r["step"] in short], short)["selected"]
    with (dest / "selection.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["selected"])


def worker(mode, root, key):
    sys.path.append(os.environ["MTX_SITE"])
    out = root / "evaluation"
    training_sha = json.loads((root / "split.json").read_text())["train"]["sha256"]
    from e1_player import players
    with players(key.split("-")[0]):
        replay(mode, root, key, out, training_sha)


def replay(mode, root, key, out, training_sha):
    if mode == "select":
        select(root / key, out / key, training_sha)
    elif mode == "pair":
        from e1_pair import paired
        checks = dict(line.split("  ")[::-1] for line in (out / "locked.sha256").read_text().splitlines())
        assert checks[f"{key}/selection.json"] == digest(out / key / "selection.json")
        runs = root.parent.parent if root.name == "reselect" else root.parent
        paths = [REPO, out / key, root / key, BASE, runs / "stage4-1ae55bd/refs",
                 runs / "wp1-009d456/refs"]
        paired(key.split("-")[0], training_sha=training_sha, paths=paths)
    else:
        raise ValueError(mode)


def evaluate(root, keys):
    out = root / "evaluation"
    reselect = root.name == "reselect"
    out.mkdir(exist_ok=reselect)
    (out / "revision").write_text(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True))
    if reselect:
        assert keys == OLD
    elif root.name == "e7":
        assert keys == ["PGA-42","PGA-123","PGAH-42","PGAH-123"]
    elif root.name == "e6":
        assert keys == KEYS
    elif root.name == "e5":
        assert keys == ["P-42", "P-123", "PG-42", "PG-123"]
    elif root.name == "e4":
        assert keys == ["Y-42", "Y-123", "YL-42", "YL-123"]
    elif root.name == "e3":
        assert keys == ["C-42", "C-123", "H-42", "H-123"]
        assert PLAN["steps"] == json.loads((REPO / "configs/e3.json").read_text())["steps"]
    else:
        assert keys in (["C-42", "C-123"], ["C-42", "C-123", "A-42", "A-123"])

    def batch(mode):
        jobs = {}
        for key in keys:
            with (out / f"{key}.{mode}.log").open("x") as log:
                jobs[key] = subprocess.Popen([sys.executable, "-Bu", __file__, mode, root, key],
                                             stdout=log, stderr=subprocess.STDOUT, cwd=out)
        results = {k: p.wait() for k, p in jobs.items()}
        print(mode, results)
        if any(results.values()):
            raise RuntimeError(mode)

    def locked():
        return "".join(f"{digest(out / k / 'selection.json')}  {k}/selection.json\n" for k in keys)

    if not reselect:
        batch("select")
    lock = out / "locked.sha256"
    with lock.open("x") as f:
        f.write(locked())
    if reselect:
        (out/"reselect_locked.sha256").hardlink_to(lock)
    seal = digest(lock)
    print("before paired replay", seal)
    assert lock.read_text() == locked()
    batch("pair")
    assert digest(lock) == seal and lock.read_text() == locked()
    print("after paired replay", seal)


if __name__ == "__main__":
    worker(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
