"""Recreate the paired report with only the Python standard library."""

import csv
import hashlib
import json
import math
import statistics
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE / "evidence"
CONDITIONS = ("nominal", "slip", "load", "push", "jitter")
LOCKS = {
    "train": "3ae4ae4b5d78e09e391eb5d75686436cd95f40f6b6ab61e506b5a4c20fba93f7",
    "test": "8b98d88581ef22792e1bc38e9c128ecc23a3cc65778c42c31b91036414935e0e",
}


def report(evidence=E, seeds=(42, 123), policy=None):
    for tag, expected in LOCKS.items():
        if (
            hashlib.sha256((HERE / "locks" / (tag + ".json")).read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError(tag)
    test = json.loads((HERE / "locks/test.json").read_text())
    with (evidence / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    idx = {(int(r["seed"]), r["case"], r["engine"], r["clip"]): r for r in rows}
    summary = json.loads((evidence / "summary.json").read_text())
    groups = {(s["seed"], s["case"], s["engine"]): s for s in summary}
    groups_expected = len(seeds) * len(CONDITIONS) * 2
    if (
        len(idx) != len(rows)
        or len(rows) != groups_expected * len(test)
        or len(summary) != groups_expected
    ):
        raise ValueError("coverage")
    columns = (
        "failed",
        "survival_s",
        "g_mpjpe_mm",
        "mpjpe_mm",
        "vel_mm_s",
        "acc_mm_s2",
    )
    for seed, c in product(seeds, CONDITIONS):
        sides = []
        for engine in ("mj", "mx"):
            key = (seed, c, engine)
            s = groups.pop(key)
            if s["n"] != len(test):
                raise ValueError("wrong denominator")
            trials = []
            for ref in test:
                t = idx.pop((*key, Path(ref["name"]).stem))
                n = ref["steps"]
                fail = int(t["first"] or 0)
                if (
                    (policy is not None and t["policy"] != policy)
                    or not 0 <= fail <= n
                    or int(t["n_steps"]) != n
                    or int(t["failed"]) != int(fail > 0)
                    or float(t["survival_s"]) != (fail or n) * 0.02
                    or int(t["overlap"]) != len(ref["e7_windows"])
                ):
                    raise ValueError(key)
                trials.append(t)
            for metric in columns:
                if not math.isclose(
                    statistics.mean(float(t[metric]) for t in trials),
                    s[metric],
                    abs_tol=1e-9,
                ):
                    raise ValueError((key, metric))
            sides.append(trials)
        pairs = list(zip(*sides, strict=True))
        if any(a["policy"] != b["policy"] for a, b in pairs):
            raise ValueError("unpaired")
        # Historical E7 source overlap is irrelevant to the S2 training split.
        for group in ("all", "no_source_overlap") if policy is None else ("all",):
            subset = [
                (a, b) for a, b in pairs if group == "all" or int(a["overlap"]) == 0
            ]
            counts = [
                sum((int(a["failed"]), int(b["failed"])) == k for a, b in subset)
                for k in product((0, 1), repeat=2)
            ]
            yield {
                "seed": seed,
                "case": c,
                "group": group,
                "n": len(subset),
                **dict(
                    zip(
                        ("both_survive", "mx_only_fails", "mj_only_fails", "both_fail"),
                        counts,
                        strict=True,
                    )
                ),
                **{
                    "delta_" + k: statistics.mean(
                        float(b[k]) - float(a[k]) for a, b in subset
                    )
                    for k in columns
                },
            }
    if groups or idx:
        raise ValueError("unexpected entries")


if __name__ == "__main__":
    import sys

    data = list(report())
    w = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
