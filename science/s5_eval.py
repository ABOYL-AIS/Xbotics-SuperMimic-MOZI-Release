"""Require a verified training endpoint before accessing Subject-5."""
import argparse
import csv
import json
import numpy as np
import benchmark as b
from collect_s2 import scheduler_result
from s5_plan import HERE, TEST, TRAIN, jobs, parent, record_survivors, validate
from verify import verify_trials


def endpoint(key):
    arm, seed, n = jobs()[key]
    run = b.ROOT / "s5/jobs" / key
    d = json.loads((HERE / "s5_dispatch.json").read_text())[key]
    scheduler, log = scheduler_result(run, d["id"])
    names = ("latest.pt", "policy.onnx", "train.jsonl", "git_commit.txt")
    if (run / "done.sha256").read_text().splitlines() != [
            f"{b.sha(run / name)}  {name}" for name in names]:
        raise ValueError("training digest mismatch")
    validate(key, (run / "git_commit.txt").read_text().splitlines(),
             [json.loads(x) for x in (run / "train.jsonl").read_text().splitlines()], scheduler)
    for split, sha in (("train", TRAIN), ("test", TEST)):
        if b.sha(HERE / "locks" / (split + ".json")) != sha:
            raise ValueError("manifest digest")
    print(key, n, scheduler["job_id"], "training verified", flush=True)
    return {seed: run / "policy.onnx"}


def deviations(dest, seed, rows):
    refs = {}
    for r in rows:
        with np.load(b.ROOT / r["file"]) as data:
            refs[r["name"][:-4]] = data["body_pos_w"][1:, 0, :2].astype(float)
    result = []
    before = b.ROOT / f"eval-sm-{seed}"
    if b.sha(before / "trials.csv") != parent(seed)["trials_crlf_sha256"]:
        raise ValueError("changed S2 baseline")
    for tag, folder in (("sm", before), ("new", dest)):
        with (folder / "trials.csv").open() as f:
            for t in csv.DictReader(f):
                if t["failed"] != "0":
                    continue
                clip, case, engine = (t[k] for k in ("clip", "case", "engine"))
                path = folder / f"{seed}-{clip}-{case}-{engine}.npz"
                if b.sha(path) != t["trace"]:
                    raise ValueError("changed survivor trace")
                with np.load(path) as tr:
                    xy = tr["xyz"][:, 0, :2]
                ref = refs[clip]
                lengths = [np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in (ref, xy)]
                drift = np.linalg.norm(xy - ref, axis=1)
                result.append([tag, clip, case, engine, *map(float, lengths),
                               float(drift.mean()), float(drift.max())])
    record_survivors(dest / "survivors.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("key", choices=jobs())
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    policies = endpoint(args.key)
    rows = b.locked("test")
    dest = b.ROOT / "s5" / ("eval-" + args.key)
    if args.verify:
        verify_trials(rows, dest, policies, 149732)
        deviations(dest, next(iter(policies)), rows)
    else:
        b.run(dest, policies, rows=rows)
