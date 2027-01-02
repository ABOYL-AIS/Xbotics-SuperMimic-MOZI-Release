"""Check a completed S2 evidence bundle and report per-engine full-length scores."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from report import CONDITIONS, LOCKS, E, report


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def arms(base):
    if base.name == "s5":
        return ("curr-sm", "rev-sm")
    return ("dr", "kl", "short") if base.name == "s3" else ("sm", "ppo", "mx")


def scores(folder, base=E / "s2"):
    arm, tag = folder.name.rsplit("-", 1)
    seed = int(tag)
    meta = json.loads((folder / "receipt.json").read_text())
    done = meta["done"]
    trials = (folder / "trials.csv").read_bytes()
    scheduler = meta["scheduler"]
    expected_seconds = (
        round(scheduler["end_ts"] - scheduler["start_ts"], 3)
        if scheduler.get("exit_code") == 0
        else None
    )
    if (
        arm not in arms(base)
        or seed not in {42, 123, 456}
        or meta["job"] != folder.name
        or meta["locks"] != LOCKS
        or scheduler["exit_code"] != 0
        or meta["job_wall_s"] != expected_seconds
        or meta["job_wall_s"] <= 0
        or not all(
            re.fullmatch(r"[0-9a-f]{40}", meta[k])
            for k in ("eval_commit", "train_commit")
        )
        or meta["verify"] != "PASS 65 pairs 1497320 endpoints"
        or done["train.jsonl"] != digest(folder / "train.jsonl")
        or done["git_commit.txt"] != digest(folder / "git_commit.txt")
        or meta["summary_sha256"] != digest(folder / "summary.json")
        or meta["trials_crlf_sha256"]
        != hashlib.sha256(trials.replace(b"\n", b"\r\n")).hexdigest()
    ):
        raise ValueError(f"inconsistent receipt for {folder.name}")
    commits = (folder / "git_commit.txt").read_text().splitlines()
    if not commits:
        raise ValueError("missing commit")
    for line in commits:
        if line.split()[:3] != [meta["train_commit"], arm, tag]:
            raise ValueError("wrong training release")
    logs = [json.loads(x) for x in (folder / "train.jsonl").read_text().splitlines()]
    last = logs[-1]
    stride, steps, envs = {"mx": (1, 256, 512), "kl": (1, 1024, 512)}.get(
        arm, (128, 24576, 2048)
    )
    if base.name == "s5":
        from s5_plan import STEPS, validate
        steps = STEPS[arm]
        validate(folder.name, commits, logs, scheduler)
    if last["step"] != steps or {r["step"] for r in logs} != set(
        range(stride, steps + 1, stride)
    ):
        raise ValueError("incomplete curve")
    if any(
        r["transitions"] != r["step"] * envs or not (0 < r["seconds"] < float("inf"))
        for r in logs
    ):
        raise ValueError("wrong budget")
    if arm in ("mx", "kl"):
        source = base if arm == "mx" else base.parent / "s2"
        parent = json.loads((source / f"sm-{tag}" / "receipt.json").read_text())
        if arm == "kl" and any(
            not (0 <= r["last_minibatch_kl"] < float("inf")) for r in logs
        ):
            raise ValueError("invalid KL diagnostic")
        if any(r["parent"] != parent["done"]["policy.onnx"] for r in logs):
            raise ValueError("wrong parent")
    pairs = {r["case"]: r for r in report(folder, (seed,), done["policy.onnx"])}
    for row in json.loads((folder / "summary.json").read_text()):
        counts = pairs[row["case"]]
        yield {
            "arm": arm,
            "seed": seed,
            "transitions": last["transitions"],
            "train_loop_s": round(last["seconds"], 3),
            "job_wall_s": meta["job_wall_s"],
            "case": row["case"],
            "engine": row["engine"],
            "failures": counts["both_fail"] + counts[row["engine"] + "_only_fails"],
            "n": row["n"],
            "failure_rate": row["failed"],
            **{
                k: row[k]
                for k in (
                    "survival_s",
                    "g_mpjpe_mm",
                    "mpjpe_mm",
                    "vel_mm_s",
                    "acc_mm_s2",
                )
            },
        }


def ingest(base, job, bundle):
    names = {
        "receipt.json",
        "trials.csv",
        "summary.json",
        "git_commit.txt",
        "train.jsonl",
    }
    if set(bundle) != names or job not in {
        f"{arm}-{seed}" for arm in arms(base) for seed in (42, 123, 456)
    }:
        raise ValueError("unexpected evidence")
    base.mkdir(exist_ok=True)
    target = base / job
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        folder = Path(tmp) / job
        folder.mkdir()
        for name in names:
            (folder / name).write_text(bundle[name])
        list(scores(folder, base))
        folder.rename(target)


def indexed(base, arm, seed):
    with (base / f"{arm}-{seed}" / "trials.csv").open() as f:
        return {(r["case"], r["engine"], r["clip"]): r for r in csv.DictReader(f)}


def parent_deltas(base, rows):
    """Compare validated policies within the same seed, clip, condition and engine."""
    for seed in sorted({r["seed"] for r in rows if r["arm"] == "mx"}):
        before, after = indexed(base, "sm", seed), indexed(base, "mx", seed)
        if before.keys() != after.keys() or len(before) != 130:
            raise ValueError("unpaired target evaluation")
        for row in rows:
            if (row["arm"], row["seed"]) != ("mx", seed):
                continue
            group = row["case"], row["engine"]
            pairs = [(before[k], after[k]) for k in before if k[:2] == group]
            if len(pairs) != row["n"]:
                raise ValueError("unpaired clips")
            survived = [(a, b) for a, b in pairs if a["failed"] == b["failed"] == "0"]
            yield {
                "seed": seed,
                "case": row["case"],
                "engine": row["engine"],
                "n": len(pairs),
                "new_failures": sum(
                    a["failed"] == "0" and b["failed"] == "1" for a, b in pairs
                ),
                "recovered": sum(
                    a["failed"] == "1" and b["failed"] == "0" for a, b in pairs
                ),
                "lower_global_error": sum(
                    float(b["g_mpjpe_mm"]) < float(a["g_mpjpe_mm"]) for a, b in pairs
                ),
                "both_survive": len(survived),
                "both_survive_lower_global_error": sum(
                    float(b["g_mpjpe_mm"]) < float(a["g_mpjpe_mm"]) for a, b in survived
                ),
                "both_survive_delta_g_mpjpe_mm": (
                    statistics.mean(
                        float(b["g_mpjpe_mm"]) - float(a["g_mpjpe_mm"])
                        for a, b in survived
                    )
                    if survived
                    else None
                ),
                **{
                    "delta_" + name: statistics.mean(
                        float(b[name]) - float(a[name]) for a, b in pairs
                    )
                    for name in (
                        "failed",
                        "survival_s",
                        "g_mpjpe_mm",
                        "mpjpe_mm",
                        "vel_mm_s",
                        "acc_mm_s2",
                    )
                },
            }


def across_seeds(rows):
    """Report variability across training seeds, keeping the 13 shared clips paired."""
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row["arm"], row["case"], row["engine"]]
        if row["seed"] in group or row["n"] != 13:
            raise ValueError("duplicate seed or wrong clip count")
        group[row["seed"]] = row
    seeds = {42, 123, 456}
    for arm in sorted({r["arm"] for r in rows}):
        keys = [(arm, c, engine) for c in CONDITIONS for engine in ("mj", "mx")]
        if not all(groups[key].keys() == seeds for key in keys):
            continue
        for key in keys:
            runs = list(groups[key].values())
            out = {
                "arm": arm,
                "case": key[1],
                "engine": key[2],
                "n_seeds": len(runs),
                "clips_per_seed": 13,
                "failures": sum(r["failures"] for r in runs),
            }
            for metric in (
                "failure_rate",
                "survival_s",
                "g_mpjpe_mm",
                "mpjpe_mm",
                "vel_mm_s",
                "acc_mm_s2",
            ):
                values = [r[metric] for r in runs]
                out[metric + "_mean"] = statistics.mean(values)
                # Match Python 3.10 and newer by rounding the sample variance
                # to binary64 before the square root on both hosts.
                out[metric + "_sd"] = math.sqrt(statistics.variance(values))
            yield out


def write_csv(stream, rows):
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)


def publish(base, refresh=False, vs_parent=False, by_seed=False):
    folders = sorted(p for p in base.iterdir() if p.is_dir() and "-" in p.name)
    rows = [r for p in folders for r in scores(p, base)]
    name = "scores.csv"
    if vs_parent:
        rows = list(parent_deltas(base, rows))
        name = "mx_vs_sm.csv"
    elif by_seed:
        rows = list(across_seeds(rows))
        name = "seed_summary.csv"
    if not rows:
        raise ValueError("empty report")
    if not refresh:
        write_csv(sys.stdout, rows)
        return
    target = base / name
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        staged = Path(tmp) / target.name
        with staged.open("x", newline="") as f:
            write_csv(f, rows)
        staged.replace(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--ingest",
        metavar="JOB",
        help="validate and archive JSON from collect_s2.py on stdin",
    )
    mode.add_argument(
        "--refresh", action="store_true", help="atomically replace the selected CSV"
    )
    view = cli.add_mutually_exclusive_group()
    view.add_argument(
        "--vs-parent", action="store_true", help="MX minus its same-seed SM parent"
    )
    view.add_argument(
        "--across-seeds", action="store_true", help="only complete three-seed arms"
    )
    cli.add_argument("--s3", action="store_true", help="use only S3 evidence")
    args = cli.parse_args()
    if args.s3 and args.vs_parent:
        cli.error("--vs-parent is specific to the S2 MX contrast")
    base = E / ("s3" if args.s3 else "s2")
    if args.ingest:
        if args.vs_parent or args.across_seeds:
            cli.error("select a report only after ingest")
        ingest(base, args.ingest, json.load(sys.stdin))
        sys.exit(0)
    publish(base, args.refresh, args.vs_parent, args.across_seeds)
