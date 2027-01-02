"""Read-only NFS collection and offline replay of the separate S7-A results."""
import argparse
import io
import json
import math
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import s7_control as gate
from s7_tables import (BASE, FILES, SEEDS, aggregate, collect_eval, encode, read_plan,
                       sha, validate_eval, write_csv)

ROOT = BASE/"control"
EVAL_REV = {"ppo": "0b5fdc407b7ffd7a76e28ef6d3adabcd07032d10",
            "sm": "0bfbd08260e6a81d2bfc1802bf18f7ca338cd2aa"}
GPU = {"ppo": "NVIDIA A100 80GB PCIe", "sm": "NVIDIA GeForce RTX 4090"}
# Scheduler receipts. GPU indices refer to a single host for each arm.
PLACEMENT = {"ppo-42": ("nodeA100", 1), "ppo-123": ("nodeA100", 0),
             "ppo-456": ("nodeA100", 0), "sm-42": ("node4090", 4),
             "sm-123": ("node4090", 7), "sm-456": ("node4090", 5)}
TRAIN = ("endpoint.json", "job_meta.json", "train.jsonl", "done.sha256")
META = {"job_id", "exit_code", "start_ts", "end_ts", "avg_util_pct", "peak_vram_gb", "scope"}


def collect(key):
    root = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    arm = key.split("-")[0]
    end = gate.endpoint(root, key)
    queue = "ppo-42-r1" if key == "ppo-42" else key
    meta, = (root/"lease").glob(f"*/jobs/{queue}/job_meta-{gate.JOBS[key]}.json")
    device, = re.findall(r'^\s*"cuda:0"\s*:\s*"([^"]+)"',
                         (meta.parent/"run.log").read_text(), re.M)
    if device != GPU[arm] or set(json.loads(meta.read_bytes())) != META:
        raise ValueError("unexpected device or scheduler fields")
    name = "control_"+key
    d = root/("eval-"+name)
    raw = (d/"endpoint.json").read_bytes()
    log = d.with_suffix(".log").read_text().splitlines()
    stamps = [json.loads(line) for line in log if line.startswith('{"git_commit":')]
    if encode(json.loads(raw)) != encode(end) or encode(stamps) != encode([end, end]):
        raise ValueError("evaluation and training receipts differ")
    bundle = collect_eval(name, end["policy"], EVAL_REV[arm])
    bundle.update({"endpoint.json": raw.decode(), "job_meta.json": meta.read_bytes().decode()})
    for file in ("train.jsonl", "done.sha256"):
        bundle[file] = (root/"jobs"/key/file).read_bytes().decode()
    return bundle


def validate(key, bundle, plan):
    arm, seed = key.split("-")
    job = gate.budget(arm, int(seed))
    end = json.loads(bundle["endpoint.json"])
    meta = json.loads(bundle["job_meta.json"])
    elapsed = meta["end_ts"] - meta["start_ts"]
    if (set(meta) != META or meta["scope"] != "task_pid" or meta["job_id"] != gate.JOBS[key]
            or type(meta["exit_code"]) is not int or meta["exit_code"] != 0
            or not 0 < elapsed < math.inf or not 0 < meta["peak_vram_gb"] < math.inf
            or not 0 <= meta["avg_util_pct"] <= 100):
        raise ValueError("scheduler receipt")
    train = bundle["train.jsonl"]
    if not train.endswith("\n"):
        raise ValueError("partial training log")
    last = gate.check_rows(job, [json.loads(line) for line in train.splitlines()])
    done = bundle["done.sha256"]
    matches = re.findall(r"^([a-f0-9]{64})  (.+)$", done, re.M)
    if ([name for _,name in matches] != list(gate.FILES)
            or done != "".join(f"{h}  {name}\n" for h,name in matches)
            or matches[0][0] != sha((gate.REV+"\n").encode())
            or matches[2][0] != end["policy"] or matches[3][0] != sha(train.encode())):
        raise ValueError("checkpoint manifest")
    prior = []
    if key == "ppo-42":
        prior = [dict(id=gate.INITIAL, archive=gate.ARCHIVE, accounting=dict(
            valid_interactions=0, discarded_interactions=0, last_checkpoint=None,
            phase="initial reset", reason="Warp graph creation OOM", action="fresh start on larger GPU"))]
    if (encode(end["job"]) != encode(job) or end["git_commit"] != gate.REV
            or end["job_id"] != gate.JOBS[key] or end["seconds"] != last["seconds"]
            or end["seconds"] > elapsed or end["manifest"] != sha(done.encode())
            or end["receipt"] != sha(bundle["job_meta.json"].encode())
            or not re.fullmatch("[a-f0-9]{64}", end["log"])
            or encode(end["interruptions"]) != encode(prior)
            or end["interactions_per_second"] != job["transitions"]/end["seconds"]):
        raise ValueError("unmatched training endpoint")
    evaluation = {k:v for k,v in bundle.items() if k not in TRAIN}
    receipt = json.loads(evaluation["receipt.json"])
    if type(receipt["rc"]) is not int or set(receipt["sha256"]) != set(FILES):
        raise ValueError("evaluation receipt")
    trials = validate_eval("control_"+key, plan, evaluation, end["policy"], EVAL_REV[arm])
    host, index = PLACEMENT[key]
    stats = dict(key=key, job_id=end["job_id"], host=host, gpu=GPU[arm], gpu_index=index, envs=job["envs"],
                 steps=last["step"], transitions=last["transitions"], adam=last.get("adam",""),
                 loop_s=end["seconds"], interactions_s=end["interactions_per_second"],
                 job_s=elapsed, peak_vram_gb=meta["peak_vram_gb"])
    return stats, trials


def render(arm, bundles, plan):
    keys = [f"{arm}-{s}" for s in SEEDS]
    if set(bundles) != set(keys):
        raise ValueError("need all three matched seeds")
    training, data = [], {}
    for key in keys:
        row, data[key] = validate(key, bundles[key], plan)
        training.append(row)
    tables = aggregate(plan, data, arms=[arm], comparisons=[])
    tables.pop("pairs")
    tables["training"] = training
    files = {f"{key}/{name}":text.encode() for key in keys for name,text in bundles[key].items()}
    for name, rows in tables.items():
        stream = io.StringIO()
        if rows:
            write_csv(stream, rows)
        else:
            stream.write("key,case,engine,clip,g_mpjpe_mm\n")
        files[name+".csv"] = stream.getvalue().encode()
    return files


def check(folder, files):
    actual = {str(f.relative_to(folder)): f for f in folder.rglob("*") if f.is_file()}
    if actual.keys() != files.keys() or any(actual[f].read_bytes()!=raw for f,raw in files.items()):
        raise ValueError("control archive differs: "+folder.name)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=EVAL_REV)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--ingest", action="store_true")
    mode.add_argument("--raw", action="store_true")
    args = cli.parse_args()
    arm = args.arm
    folder = ROOT/arm
    keys = [f"{arm}-{s}" for s in SEEDS]
    plan = read_plan()
    if args.collect or args.raw:
        bundles = {k:collect(k) for k in keys}
    elif args.ingest:
        bundles = json.load(sys.stdin)
    else:
        bundles = {k:{p.name:p.read_bytes().decode() for p in (folder/k).iterdir()} for k in keys}
    files = render(arm, bundles, plan)
    if args.collect:
        print(json.dumps(bundles, allow_nan=False))
        return
    if args.ingest:
        ROOT.mkdir(exist_ok=True)
        if folder.exists():
            raise FileExistsError(folder)
        with TemporaryDirectory(dir=ROOT) as tmp:
            stage = Path(tmp)/arm
            for name, raw in files.items():
                out = stage/name
                out.parent.mkdir(parents=True, exist_ok=True)
                with out.open("xb") as f:
                    f.write(raw)
            check(stage, files)
            stage.rename(folder)
    check(folder, files)
    print("S7-A", arm, "3 endpoints, 3930 trials, 4 tables match")


if __name__ == "__main__":
    main()
