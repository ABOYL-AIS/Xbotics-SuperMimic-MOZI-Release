"""Join before/after results on motion and delay, retaining both bounded candidates."""

import csv
import json
import sys
from pathlib import Path


def collect(folder, diagnostics):
    diag = json.loads(diagnostics.read_text())
    limits = {(r["clip"], r["delay_ms"]): r for r in diag["mx_limit_trials"]}
    rows = {}
    with (folder / "paired.csv").open() as f:
        for row in csv.DictReader(f):
            key = row.pop("clip"), int(row.pop("delay_ms"))
            if key in rows:
                raise ValueError("Duplicate condition")
            for name in ("physics_outside", "control_outside", "max_excess_rad"):
                row["mx_" + name] = limits[key][name]
            rows[key] = row
    if rows.keys() != limits.keys() or len(rows) != 15:
        raise ValueError("Incomplete fixed set")
    return rows


def summarize(label, trials, before):
    result = {"policy": label}
    other = [k for k in trials if k[0] != "02_slow_walk"]
    for side in ("mj", "mx"):
        for metric in ("survived", "success"):
            col = side + "_" + metric
            result[col] = sum(r[col] == "True" for r in trials.values())
        for delay in (16, 24, 32):
            result[f"{side}_walk_xy_{delay}ms_m"] = trials["02_slow_walk", delay][side + "_xy_rmse_m"]
        for metric in ("root_rmse_m", "joint_rmse_rad"):
            col = side + "_" + metric
            changes = [float(trials[k][col]) - float(before[k][col]) for k in other]
            result[col + "_other12_mean_delta"] = sum(changes) / len(changes)
            result[col + "_other12_worse_count"] = sum(v > 0 for v in changes)
    for col in ("contact_xor_right_of_1000", "contact_xor_left_of_1000",
                "mx_physics_outside", "mx_control_outside"):
        result[col.replace("_of_1000", "_of_15000")] = sum(int(r[col]) for r in trials.values())
    return result


def main(records, train, velocity=None):
    before = collect(records / "stage2-2bc2d70",
                     records / "stage3-preflight-1a27c36/diagnostics.json")
    policies = {"baseline": before}
    for step in ("0256", "0512"):
        folder = train.with_name(train.name + "-eval-" + step)
        policies["iter" + step] = collect(folder, folder / "diagnostics.json")
    if velocity is not None:
        policies["velocity0256"] = collect(velocity, velocity / "diagnostics.json")
    if velocity is not None:
        stats = [summarize(label, trials, before) for label, trials in policies.items()]
        with (train / "summary.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(stats[0]))
            writer.writeheader()
            writer.writerows(stats)
    joined = []
    for clip, delay in before:
        row = {"clip": clip, "delay_ms": delay}
        for label, trials in policies.items():
            row.update({label + "_" + k: v for k, v in trials[clip, delay].items()})
        joined.append(row)
    dest = "comparison_all.csv" if velocity is not None else "comparison.csv"
    with (train / dest).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(joined[0]))
        writer.writeheader()
        writer.writerows(joined)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
