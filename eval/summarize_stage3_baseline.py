"""Verify archived Stage-2 results and summarize the additional baseline diagnostics."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path


def summarize(run, archive=None):
    matched = []
    for name in ("frames.csv.gz", "errors.csv.gz", "contacts.csv.gz", "interface.json",
                 "free_prefix.csv", "paired.csv", "paired.json", "mj_limit_sensitivity.json"):
        if archive is None:
            break
        opener = gzip.open if name.endswith(".gz") else open
        with opener(run / name, "rb") as fresh, opener(archive / name, "rb") as original:
            if fresh.read() != original.read():
                raise ValueError(f"Frozen baseline changed: {name}")
        matched.append(name)

    expected = json.loads((run / "paired.json").read_text())["trials"]
    trials = {(t["clip"], t["delay_ms"]): {
        "physics_steps": 0, "physics_outside": 0, "control_outside": 0, "max_excess_rad": 0.0
    } for t in expected}
    with gzip.open(run / "mx_limits.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            trial = trials[row["clip"], int(row["delay_ms"])]
            trial["physics_steps"] += 1
            step = int(row["physics_step"])
            outside = int(row["axes_outside"]) > 0
            if step != trial["physics_steps"] or int(row["control_endpoint"]) != (step % 5 == 0):
                raise ValueError("Inconsistent physics or control endpoint")
            trial["physics_outside"] += outside
            trial["control_outside"] += outside and step % 5 == 0
            trial["max_excess_rad"] = max(trial["max_excess_rad"], float(row["max_excess_rad"]))
    if len(trials) != 15 or any(t["physics_steps"] != 1000 for t in trials.values()):
        raise ValueError("Incomplete limit log")
    with gzip.open(run / "interface_bam.csv.gz", "rt") as f:
        groups = defaultdict(set)
        model_gap = readback_gap = 0.0
        for row in csv.DictReader(f):
            key = tuple(int(row[n]) for n in ("delay_ms", "control_step", "substep"))
            if row["joint"] in groups[key]:
                raise ValueError("Duplicate joint sample")
            groups[key].add(row["joint"])
            requested = float(row["mx_requested_Nm"])
            model_gap = max(model_gap, abs(float(row["mj_budget_Nm"]) - requested))
            readback_gap = max(readback_gap, abs(float(row["mx_readback_Nm"]) - requested))
    if len(groups) != 75 or any(len(joints) != 19 for joints in groups.values()):
        raise ValueError("Incomplete friction log")
    return {
        "verified_archive_files": matched,
        "mx_limit_trials": [dict(clip=c, delay_ms=d, **t) for (c, d), t in trials.items()],
        "mx_physics_outside_of_15000": sum(t["physics_outside"] for t in trials.values()),
        "mx_control_outside_of_3000": sum(t["control_outside"] for t in trials.values()),
        "max_excess_rad": max(t["max_excess_rad"] for t in trials.values()),
        "bam_axis_samples": sum(map(len, groups.values())),
        "max_mj_minus_mx_requested_abs_Nm": model_gap,
        "max_mx_requested_minus_readback_abs_Nm": readback_gap,
    }


if __name__ == "__main__":
    result = summarize(*map(Path, sys.argv[1:]))
    print(json.dumps(result, indent=2, allow_nan=False))
