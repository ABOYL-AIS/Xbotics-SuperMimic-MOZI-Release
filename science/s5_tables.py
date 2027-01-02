"""Validate compact S5 evidence offline. No endpoint selection."""
import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from statistics import mean

from collect_s2 import collect
from s2 import E, digest, indexed, scores, write_csv
from s3_pairs import compare
from s5_plan import HERE, jobs, parent

BASE = E / "s5"
FILES = {"trials.csv", "train.jsonl", "receipt.json", "summary.json",
         "git_commit.txt", "survivors.json"}


def collect_job(key):
    root = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/sci-bench"
    job_id = json.loads((HERE / "s5_dispatch.json").read_text())[key]["id"]
    bundle = collect(root, key, job_id)
    path = root / "s5" / ("eval-" + key) / "survivors.json"
    bundle[path.name] = path.read_text()
    receipt = json.loads(bundle["receipt.json"])
    receipt["survivors_sha256"] = digest(path)
    arm, seed, _ = jobs()[key]
    receipt["parent_sha256"] = (parent(seed)["done"]["latest.pt"]
                                if arm == "curr-sm" else None)
    bundle["receipt.json"] = json.dumps(receipt, sort_keys=True, indent=2) + "\n"
    return bundle


def flags(trials, rows):
    survivors = {k for k, t in trials.items() if t["failed"] == "0"}
    out = set()
    for clip, case, engine, ref, xy, avg, peak in rows:
        k = case, engine, clip
        if (k not in survivors or not all(math.isfinite(v) and v >= 0 for v in
                                         (ref, xy, avg, peak)) or peak < avg):
            raise ValueError("invalid survivor")
        survivors.remove(k)
        if (ref > 1 and xy < 0.5 * ref) or float(trials[k]["g_mpjpe_mm"]) > 500:
            out.add(k)
    if survivors:
        raise ValueError("missing survivor")
    return out


def joint_errors(group, before, after):
    both = [(before[k], after[k]) for k in before if k[:2] == group
            and before[k]["failed"] == after[k]["failed"] == "0"]
    for m in ("g_mpjpe_mm", "mpjpe_mm"):
        for i, tag in enumerate(("sm", "new")):
            yield "both_" + tag + "_" + m, (mean(float(pair[i][m]) for pair in both)
                                               if both else "")
        yield "both_delta_" + m, (mean(float(b[m])-float(a[m]) for a,b in both)
                                   if both else "")


def tables(folder):
    arm, seed, _ = jobs()[folder.name]
    old = list(scores(E / "s2" / f"sm-{seed}"))
    new = list(scores(folder, BASE))
    before, after = indexed(E / "s2", "sm", seed), indexed(folder.parent, arm, seed)
    meta = json.loads((folder / "receipt.json").read_text())
    path = folder / "survivors.json"
    if meta["parent_sha256"] != (parent(seed)["done"]["latest.pt"] if arm == "curr-sm" else None):
        raise ValueError("wrong receipt parent")
    if digest(path) != meta["survivors_sha256"]:
        raise ValueError("changed deviations")
    rows = json.loads(path.read_text())
    if any(r[0] not in ("sm", "new") for r in rows):
        raise ValueError("invalid tag")
    deviations = {tag: flags(data, [r[1:] for r in rows if r[0] == tag])
                  for tag, data in (("sm", before), ("new", after))}
    paired = []
    for row in compare(before, after):
        group = row["case"], row["engine"]
        result = dict(arm=arm, seed=seed, **row, **dict(joint_errors(group, before, after)))
        for tag, dataset in (("sm", old), ("new", new)):
            entry, = [x for x in dataset if (x["case"], x["engine"]) == group]
            for metric in ("failures", "survival_s", "g_mpjpe_mm", "mpjpe_mm"):
                field = "total_failures" if metric == "failures" else metric
                result[tag + "_" + field] = entry[metric]
            clips = sorted(k[2] for k in deviations[tag] if k[:2] == group)
            result[tag + "_flags"] = len(clips)
            result[tag + "_flagged_clips"] = "|".join(clips)
        if (result["new_total_failures"] != row["new_failures"] + row["both_failed"]
                or result["sm_total_failures"] != row["recovered"] + row["both_failed"]):
            raise ValueError("inconsistent failure counts")
        paired.append(result)
    matrix = []
    if arm == "rev-sm":
        for source, data in (("mj", old), ("mx", new)):
            for r in data:
                matrix.append(dict(source=source, target=r["engine"],
                                   loop_steps_s=round(r["transitions"]/r["train_loop_s"], 2), **r))
    return new, paired, matrix


def ingest(key, bundle):
    if set(bundle) != FILES or key not in jobs():
        raise ValueError("unexpected input")
    BASE.mkdir(exist_ok=True)
    dest = BASE / key
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        folder = Path(tmp) / key
        folder.mkdir()
        for name, data in bundle.items():
            (folder / name).write_text(data)
        tables(folder)
        folder.rename(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect", choices=jobs())
    mode.add_argument("--ingest", choices=jobs())
    mode.add_argument("--refresh", action="store_true")
    mode.add_argument("--pairs", action="store_true")
    mode.add_argument("--transfer", action="store_true")
    cli.add_argument("--complete", action="store_true")
    args = cli.parse_args()
    if args.collect:
        print(json.dumps(collect_job(args.collect)))
    elif args.ingest:
        ingest(args.ingest, json.load(sys.stdin))
    else:
        keys = [k for k in jobs() if (BASE / k).is_dir()]
        if not keys or (args.complete and len(keys) != 6):
            raise ValueError("incomplete S5")
        runs = [tables(BASE / k) for k in keys]
        data = [[r for run in runs for r in run[i]] for i in range(3)]
        if args.refresh:
            with tempfile.TemporaryDirectory(dir=BASE) as tmp:
                for name, records in zip(("scores", "pairs", "transfer"), data):
                    if not records:
                        continue
                    path = Path(tmp) / (name + ".csv")
                    with path.open("x", newline="") as f:
                        write_csv(f, records)
                    path.replace(BASE / path.name)
        else:
            if args.transfer and not data[2]:
                cli.error("no reverse endpoints verified yet")
            write_csv(sys.stdout, data[2 if args.transfer else int(args.pairs)])
