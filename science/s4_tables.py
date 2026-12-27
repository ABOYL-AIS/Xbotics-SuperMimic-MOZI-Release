"""Rebuild compact S4 tables offline. Reject partial endpoints or changed receipts."""
import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path

from s4_plan import ARMS, HERE, dispatch, files, plan

E = HERE / "evidence/s4"
CASES = ("nominal", "slip", "load", "push", "jitter")
FIELDS = ("failed", "survival_s", "g_mpjpe_mm", "mpjpe_mm", "vel_mm_s", "acc_mm_s2")
LEGACY_WP1_COMMIT = "4f42b69041453c7675a77468f0e3c4865a10e281"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bundle(key):
    dest = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/sci-bench/s4" / ("eval-" + key)
    log = dest.with_suffix(".log").read_bytes()
    if dest.with_suffix(".rc").read_text().strip() != "0":
        raise ValueError("evaluation failed")
    job, arm, _, _, suite = dict(plan())[key]
    pairs, steps = {"ua": (140, 3011360), "subject": (65, 1497320), "wp1": (15, 6000)}[suite]
    if log.splitlines().count(f"PASS {pairs} pairs {steps} endpoints".encode()) != 1:
        raise ValueError("verification missing")
    times = re.findall(rb"^real\s+(\d+)m([\d.]+)s$", log, re.M)
    bench, check = [round(60*int(m) + float(s), 3) for m, s in times]
    r = json.loads((dest / "receipt.json").read_text())
    commit = dest.with_suffix(".git_commit.txt").read_text().strip()
    r.update(eval_commit=commit,
             eval_log=sha(log), benchmark_s=bench, verify_s=check)
    data = {"receipt.json": json.dumps(r, indent=2, sort_keys=True)+"\n",
            "summary.json": (dest/"summary.json").read_text(),
            "trials.csv": (dest/"trials.csv").read_text()}
    if arm != "sm":
        data["eval_commit"] = commit
        data["train.jsonl"] = (dest.parent/"jobs"/job/"train.jsonl").read_bytes().decode()
    return data


def timing_path(job):
    return E/"timing"/(job + ".jsonl.gz")


def check_timing(job, arm, n, info, data):
    # Old WP1 keys already have a reviewed version and a tracked S2 journal.
    commit = LEGACY_WP1_COMMIT if arm == "sm" else data.get("eval_commit")
    if (not isinstance(commit, str) or not re.fullmatch("[0-9a-f]{40}", commit)
            or commit == "0"*40 or info.get("eval_commit") != commit):
        raise ValueError("evaluation revision mismatch")
    journal = ((HERE/"evidence/s2"/job/"train.jsonl").read_bytes() if arm == "sm"
               else data["train.jsonl"].encode())
    if sha(journal) != info["done"]["train.jsonl"]:
        raise ValueError("training journal changed")
    # A restart may repeat a step. Mirror s4_eval.endpoint's last occurrence.
    rows = [json.loads(line) for line in journal.splitlines()]
    if not rows or rows[-1]["transitions"] != ARMS[arm][-1]:
        raise ValueError("incomplete training journal")
    node = next((r for r in reversed(rows) if r["transitions"] == n), None)
    if (node is None or node["step"] * (512 if arm == "native" else 2048) != n
            or type(info.get("seconds")) not in (int, float)
            or not 0 < info["seconds"] < math.inf or info["seconds"] != node["seconds"]):
        raise ValueError("timing mismatch")


def checked(key, data):
    job, arm, seed, n, suite = dict(plan())[key]
    info = json.loads(data["receipt.json"])
    check_timing(job, arm, n, info, data)
    summary = json.loads(data["summary.json"])
    rows = list(csv.DictReader(io.StringIO(data["trials.csv"])))
    d = dispatch(job)
    train = HERE / ("s4locks" if arm.startswith("ua-") else "locks") / "train.json"
    lock = {"subject": HERE/"locks/test.json", "ua": HERE/"s4locks/test.json",
            "wp1": HERE.parent/"configs/wp1-lock.json"}[suite]
    metadata = json.loads(lock.read_text())
    lengths = ({k: 200 for k in metadata["references"]} if suite == "wp1"
               else {Path(r["file"]).stem: r["steps"] for r in metadata})
    policy = info["done"].get(f"nodes/{n}/policy.onnx", info["done"]["policy.onnx"])
    expected = dict(job=job, arm=arm, seed=seed, transitions=n, suite=suite, policy=policy,
                    train_lock=sha(train.read_bytes()), test_lock=sha(lock.read_bytes()),
                    train_commit=d["revision"], summary=sha(data["summary.json"].encode()),
                    trials=sha(data["trials.csv"].replace("\n", "\r\n").encode()))
    if (any(info[k] != v for k, v in expected.items())
            or set(info["done"]) != set(files(arm))
            or info["scheduler"]["exit_code"] != 0
            or info["scheduler"]["job_id"] != d["id"]):
        raise ValueError("provenance changed")
    todo = set(itertools.product(lengths, CASES, ("mj", "mx")))
    for row in rows:
        todo.remove((row["clip"], row["case"], row["engine"]))
        if (int(row["seed"]) != seed or int(row["n_steps"]) != lengths[row["clip"]]
                or row["policy"] != policy):
            raise ValueError("trial mismatch")
    groups = set(itertools.product(CASES, ("mj", "mx")))
    for entry in summary:
        c, e = entry["case"], entry["engine"]
        groups.remove((c,e))
        rs = [r for r in rows if (r["case"], r["engine"]) == (c,e)]
        if entry["n"] != len(lengths) or entry["seed"] != seed or any(
            not math.isclose(entry[k], math.fsum(float(t[k]) for t in rs)/len(rs),
                             rel_tol=1e-12, abs_tol=1e-10) for k in FIELDS
        ):
            raise ValueError("summary changed")
    if todo or groups:
        raise ValueError("missing pairs")
    return [dict(suite=suite, arm=arm, seed=seed, transitions=n,
                 train_wall_s=info["seconds"], transitions_per_s=n/info["seconds"],
                 case=r["case"], engine=r["engine"], n=r["n"],
                 **{k:r[k] for k in FIELDS}) for r in summary]


def read(folder):
    data = {k:(folder/k).read_text() for k in ("receipt.json", "trials.csv", "summary.json")}
    job, arm, *_ = dict(plan())[folder.name]
    if arm != "sm":
        data["eval_commit"] = (folder/"eval_commit.txt").read_text().strip()
        data["train.jsonl"] = gzip.decompress(timing_path(job).read_bytes()).decode()
    return data


def ingest(key, data):
    checked(key, data)
    job, arm, *_ = dict(plan())[key]
    folder = E/key
    if folder.exists():
        raise FileExistsError(key)
    if arm != "sm":
        path = timing_path(job)
        path.parent.mkdir(exist_ok=True, parents=True)
        journal = data["train.jsonl"].encode()
        if path.exists():
            if gzip.decompress(path.read_bytes()) != journal:
                raise ValueError("different journal for the same job")
        else:
            with path.open("xb") as f:
                f.write(gzip.compress(journal, mtime=0))
    folder.mkdir(parents=True)
    if arm != "sm":
        (folder/"eval_commit.txt").write_text(data["eval_commit"]+"\n")
    for name in ("receipt.json", "summary.json", "trials.csv"):
        (folder/name).write_text(data[name])


def transfer():
    """Only print the matrix when all native seeds have passed paired FK."""
    out = io.StringIO()
    writer = None
    for key, (job, arm, seed, n, _) in plan():
        if arm != "native":
            continue
        target = checked(key, read(E/key))
        sm = HERE / "evidence/s2" / f"sm-{seed}"
        evidence = json.loads((sm/"receipt.json").read_text())
        if sha((sm/"summary.json").read_bytes()) != evidence["summary_sha256"]:
            raise ValueError("source summary changed")
        for source, rows, algorithm, budget in (
            ("mj", json.loads((sm/"summary.json").read_text()), "S2-SM", 50331648),
            ("mx", target, "native-PPO", n),
        ):
            for row in rows:
                if row["n"] != 13 or row["seed"] != seed:
                    raise ValueError("matrix coverage")
                item = dict(trained_on=source, tested_on=row["engine"], arm=algorithm,
                            transitions=budget, seed=seed, case=row["case"], n=row["n"],
                            **{k:row[k] for k in FIELDS})
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(item), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(item)
    return out.getvalue()


def table(scale=False, complete=False):
    out = io.StringIO()
    writer = None
    for key, (_,arm,*_) in plan():
        if scale and not arm.startswith("scale-"):
            continue
        if not (E/key).exists() and not complete:
            continue
        rows = checked(key, read(E/key))
        if writer is None:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
        writer.writerows(rows)
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", choices=dict(plan()))
    mode.add_argument("--ingest", choices=dict(plan()))
    mode.add_argument("--scale", action="store_true")
    mode.add_argument("--transfer", action="store_true")
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    if args.transfer:
        sys.stdout.write(transfer())
    elif args.collect:
        print(json.dumps(bundle(args.collect)))
    elif args.ingest:
        ingest(args.ingest, json.load(sys.stdin))
    else:
        sys.stdout.write(table(args.scale, args.complete))
