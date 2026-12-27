"""Recompute the primary verdicts from named joint/root endpoints and external references."""
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(out):
    report = json.loads((out / "paired.json").read_text())
    rules = report["rules"]
    groups = defaultdict(list)
    with gzip.open(out / "frames.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            groups[row["clip"], int(row["delay_ms"]), row["backend"]].append(row)
    per_axis, per_clip = [], {}
    for trial in report["trials"]:
        clip, delay = trial["clip"], trial["delay_ms"]
        totals = per_clip.setdefault(clip, {"clip": clip, "paired_trials": 0, "success_agree": 0,
                                            "survival_agree": 0, "mj_success": 0, "mx_success": 0,
                                            "mj_survived": 0, "mx_survived": 0})
        totals["paired_trials"] += 1
        with np.load(out / "refs" / (clip + ".npz"), allow_pickle=False) as ref:
            for bk in ("mj", "mx"):
                rows = groups.pop((clip, delay, bk))
                if [int(r["step"]) for r in rows] != list(range(1, 201)):
                    raise ValueError("Missing control endpoint")
                def values(keys):
                    return np.asarray_chkfinite([[float(r[k]) for k in keys] for r in rows])
                names = [str(n) for n in ref["joint_names"]]
                delta = values(["q_" + n for n in names]) - ref["joint_pos"][1:]
                rmse = np.sqrt(np.mean(delta**2, axis=0))
                xyz = values(["root_" + n for n in "xyz"])
                error = xyz - ref["root_pos_w"][1:]
                root = float(np.sqrt(np.sum(error**2, axis=1).mean()))
                quat = values(["rot_" + n for n in "wxyz"])
                up = 1.0 - 2.0 * (quat[:, 1]**2 + quat[:, 2]**2)
                fallen = np.flatnonzero((xyz[:, 2] < rules["min_height_m"]) | (up < rules["min_upright_cosine"]))
                survived = len(fallen) == 0
                joint = float(np.sqrt(np.mean(rmse**2)))
                success = survived and joint <= rules["success_joint_rmse_rad"] and root <= rules["success_root_rmse_m"]
                r = trial[bk]
                if (survived, success) != (r["survived"], r["success"]):
                    raise ValueError("Scored verdict mismatch")
                if r["first_fall_s"] != (None if survived else (int(fallen[0]) + 1) * 0.02):
                    raise ValueError("First fall mismatch")
                np.testing.assert_allclose([joint, root], [r["joint_rmse_rad"], r["root_rmse_m"]], rtol=0, atol=1e-7)
                totals[bk + "_survived"] += int(survived)
                totals[bk + "_success"] += int(success)
                per_axis.append(dict(clip=clip, delay_ms=delay, backend=bk, **dict(zip(names, rmse, strict=True))))
        for status, key in (("success", "success_agree"), ("survived", "survival_agree")):
            totals[key] += trial["mj"][status] == trial["mx"][status]
    if groups:
        raise ValueError("Unexpected trial in raw frames")
    for name, rows in (("summary.csv", list(per_clip.values())), ("joint_rmse_rad.csv", per_axis)):
        with (out / name).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
