"""Recompute the README's full-length table from per-trial records, offline."""
import csv
import json
from collections import Counter
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "evidence/s7"
ARMS = {
    "PPO-512": "control/ppo", "SM-512": "sm512", "SM-768": "control/sm",
    "Uni": "uni", "B2": "b2",
}
ENGINES = ("mj", "mx")
CASES = ("nominal", "slip", "load", "push", "jitter")


def count(folder, seed, steps):
    pending = set(product(steps, CASES, ENGINES))
    survivors = json.loads((folder / "survivors.json").read_bytes())
    paths = {(clip, case, engine): (ref, xy) for clip, case, engine, ref, xy, *_ in survivors}
    if len(paths) != len(survivors):
        raise ValueError(f"duplicate survivor in {folder.name}")
    totals = Counter()
    policies = set()
    with (folder / "trials.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            clip, engine = row["clip"], row["engine"]
            key = (clip, row["case"], engine)
            pending.remove(key)
            policies.add(row["policy"])
            if int(row["seed"]) != seed or int(row["n_steps"]) != steps[clip] or row["overlap"] != "0":
                raise ValueError((folder.name, key))
            totals[engine, "n"] += 1
            if row["failed"] == "1":
                totals[engine, "failed"] += 1
            elif row["failed"] == "0":
                ref, xy = paths.pop(key)
                if not ((ref > 1 and xy < ref / 2) or float(row["g_mpjpe_mm"]) > 500):
                    totals[engine, "unflagged"] += 1
            else:
                raise ValueError(row["failed"])
    if pending or paths or len(policies) != 1:
        raise ValueError(f"inconsistent evidence in {folder.name}")
    return totals


def main():
    test = json.loads((HERE / "s7locks/test.json").read_bytes())
    steps = {Path(row["name"]).stem: row["steps"] for row in test}
    if len(test) != 131 or len(steps) != 131:
        raise ValueError("test manifest")
    readme = (HERE.parent / "README.md").read_text().splitlines()
    total = 0
    for label, relative in ARMS.items():
        base = ROOT / relative
        seeds = (42,) if label == "B2" else (42, 123, 456)
        counts = Counter()
        for seed in seeds:
            counts.update(count(base / f"{base.name}-{seed}", seed, steps))
        total += sum(counts[e, "n"] for e in ENGINES)
        values = [" / ".join(f"{counts[e, k]:,}" for e in ENGINES) for k in ("failed", "unflagged")]
        line = f'| {label} | {len(seeds)} | {counts["mj", "n"]:,} | {values[0]} | {values[1]} |'
        print(line)
        if readme.count(line) != 1:
            raise ValueError(f"README mismatch for {label}")
    print(f"S7: {total // 2:,} pairs, {total:,} trials")


if __name__ == "__main__":
    main()
