"""Evaluate only a scheduled, verified fixed endpoint. Verify in a second process."""
import argparse
import json
from pathlib import Path

import benchmark as b
from collect_s2 import scheduler_result
from s4_plan import ARMS, HERE, dispatch, files, plan
from s4_split import split
from verify import verify_trials

D = b.ROOT / "s4"


def references(suite):
    if suite == "subject":
        return b.locked("test"), 149732, b.sha(HERE / "locks/test.json")
    if suite == "wp1":
        lock = HERE.parent / "configs/wp1-lock.json"
        rows = [dict(file=f"../wp1-009d456/refs/{key}.npz", name=key+".npz",
                     steps=200, npz=val, e7_windows=[])
                for key, val in json.loads(lock.read_text())["references"].items()]
        steps = 600
    else:
        lock = HERE / "s4locks/test.json"
        rows = split()["test"]
        if b.sha(D / "ua/test.json") != b.sha(lock):
            raise ValueError("UA lock changed")
        for r in rows:
            r["file"] = "s4/ua/" + r["file"]
        steps = 301136
    for r in rows:
        if b.sha(b.ROOT / r["file"]) != r["npz"]:
            raise ValueError("reference changed")
    if sum(r["steps"] for r in rows) != steps:
        raise ValueError("reference length")
    return rows, steps, b.sha(lock)


def endpoint(key):
    job, arm, seed, n, suite = dict(plan())[key]
    run = (b.ROOT if arm == "sm" else D) / "jobs" / job
    manifest = {f: b.sha(run / f) for f in files(arm)}
    if (run / "done.sha256").read_text().splitlines() != [
        f"{v}  {k}" for k, v in manifest.items()
    ]:
        raise ValueError("training hashes")
    d = dispatch(job)
    scheduler, log = scheduler_result(run, d["id"])
    records = (run / "git_commit.txt").read_text().splitlines()
    if not records or any(r.split()[:3] != [d["revision"], arm, str(seed)] for r in records):
        raise ValueError("training revision")
    history = [json.loads(x) for x in (run / "train.jsonl").read_text().splitlines()]
    if history[-1]["transitions"] != ARMS[arm][-1]:
        raise ValueError("incomplete budget")
    if arm == "native" and any(r["parent"] is not None for r in history):
        raise ValueError("unexpected parent")
    row = next(r for r in reversed(history) if r["transitions"] == n)
    f = "policy.onnx" if n == ARMS[arm][-1] else f"nodes/{n}/policy.onnx"
    train_lock = HERE / ("s4locks" if arm.startswith("ua-") else "locks") / "train.json"
    receipt = dict(job=job, arm=arm, seed=seed, transitions=n, suite=suite, done=manifest,
                   policy=manifest[f], seconds=row["seconds"], train_lock=b.sha(train_lock),
                   scheduler={k: scheduler[k] for k in ("job_id","start_ts","end_ts","exit_code")},
                   train_commit=d["revision"], run_log_sha256=b.sha(log), attempts=len(records))
    return {seed: run / f}, receipt


def evaluate(key, verify):
    policies, receipt = endpoint(key)
    rows, steps, lock = references(receipt["suite"])
    dest = D / ("eval-" + key)
    if verify:
        verify_trials(rows, dest, policies, steps)
        receipt.update(test_lock=lock, summary=b.sha(dest / "summary.json"),
                       trials=b.sha(dest / "trials.csv"))
        p = dest / "receipt.json"
        if p.exists():
            if json.loads(p.read_text()) != receipt:
                raise ValueError("receipt changed")
        else:
            b.save(p, receipt)
    else:
        b.run(dest, policies, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("key", choices=dict(plan()))
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    evaluate(args.key, args.verify)
