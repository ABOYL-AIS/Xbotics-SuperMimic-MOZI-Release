"""Standard-library audit of B2 files; never imports a simulator or submits a job."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

from s7_b2_ledger import (BUDGET, CAPACITY_KEY, FORMAL, LIVE, FORMAL_KEY, PROBE_KEY, check, digest, receipts,
                          schedule, validate_kl, write)
from s7_b2_gpu import eligible, validate_admission
from s7_mjlab import LOCK, ROOT

ENTRY = "c4aa0732111dbc39108b7f6dfff1e237a6927e69"
CPU = "b2-cpu.eTzCgRbo"
RECEIPT = ROOT / "evidence/s7/b2-physics.json"


CPU_SHA = "e5df8702bbcd29a29f47cd4ce7a91f1a8fe52d2b58ae7e7c211a5327b0a7a149"


def rejected_samples(lines, key):
    live = key in LIVE.values()
    prefix = "UNI IDLE_REJECT " if live else "B2 IDLE_REJECT "
    samples = [json.loads(line.removeprefix(prefix)) for line in lines if line.startswith(prefix)]
    check(len(samples) <= 1, "multiple rejections")
    numbers = {"used_mib", "utilization", "processes"}
    if not live:
        check(all(set(s) == numbers and all(type(v) is int for v in s.values()) for s in samples),
              "rejected sample")
        return samples

    from s7_uni_train import MODEL
    check(not any(line.startswith("B2 IDLE") for line in lines), "wrong origin")
    check(samples or "ValueError: not an idle exclusive B2 device" not in lines, "missing rejected sample")
    if not samples:
        return []
    s, = samples
    mode, = [mode for mode, name in LIVE.items() if name == key]
    events = [line for line in lines if line.startswith(("B2 DEVICE", "UNI IDLE"))]
    check(type(s) is dict and set(s) == numbers | {"sample", "name"}
          and type(s["name"]) is str and MODEL.fullmatch(s["name"])
          and all(type(s[k]) is int for k in numbers | {"sample"})
          and s["processes"] >= 0 and s["used_mib"] >= 0 and 0 <= s["utilization"] <= 100
          and s["sample"] in (1, 2) and len(events) == 2*s["sample"]
          and events[-1].startswith(prefix), "rejected sample")
    previous = None
    for device, line in zip(events[::2], events[1::2]):
        match = re.fullmatch(r"B2 DEVICE ([A-Za-z0-9]+) ([0-9]+)", device)
        check(match, "device evidence")
        host, total = match[1], int(match[2])
        if line.startswith(prefix):
            check(not eligible(mode, host, dict(s, total_mib=total))
                  or previous is not None and previous != (s["name"], total), "idle rejection")
        else:
            passed = re.fullmatch(r"UNI IDLE (.+) ([0-9]+) 0", line)
            check(passed and eligible(mode, host, dict(name=passed[1], total_mib=total,
                  used_mib=int(passed[2]), utilization=0, processes=0)), "invalid initial sample")
            previous = passed[1], total
            check(events[2].startswith("B2 DEVICE " + host + " "), "changed host")
    return samples


def seal(d, key, job):
    from s7_uni_train import terminal
    check(key in ("b2-42", "b2-probe-42", PROBE_KEY, *LIVE.values())
          and re.fullmatch(r"j[0-9a-f]{16}", job), "identity")
    meta, = receipts(d, key)
    if key in (CAPACITY_KEY, FORMAL_KEY):
        check(meta.name == "result.json" and re.fullmatch("gpuq-[0-9a-f]{20}", meta.parent.name),
              "receipt origin")
    else:
        check(meta.name == f"job_meta-{job}.json", "receipt origin")
    folder = d / "jobs" / key
    log = meta.parent / "run.log"
    check(meta.resolve() == meta and log.resolve() == log and folder.resolve() == folder, "scheduler originals")
    check(log.is_file() and log.stat().st_size > 0, "missing scheduler log")
    terminal(json.loads(meta.read_bytes()), job, False)
    path = meta.parent / "failure.json"
    if path.exists() or path.is_symlink():
        raise FileExistsError("already sealed")
    if key in (PROBE_KEY, *LIVE.values()) and not folder.exists() and not folder.is_symlink():
        # Admission can fail before Ledger creates the slot. Preserve the slot's absence.
        samples = rejected_samples(log.read_text().splitlines(), key)
        write(meta.parent / "failure.json", dict(job=job, receipt=digest(meta), log=digest(log),
              rejected=samples, resume=False, files={}))
        return
    check(folder.is_dir() and folder.resolve() == folder.resolve().parent / key and
          not (folder/"failure.json").exists(), "check terminal state")
    # Hash even empty partial writes after a confirmed nonzero exit.
    files = {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(folder.rglob("*")) if p.is_file() and not p.is_symlink()}
    write(folder / "failure.json", dict(job=job, files=files, receipt=digest(meta),
          log=hashlib.sha256((meta.parent/"run.log").read_bytes()).hexdigest(), resume=False))


def read(folder):
    return json.loads(folder.read_bytes())


def audit(folder, mode, revision):
    n, total = (8 if mode == "cpu" else 4096), BUDGET[mode]
    check(not any((folder/name).exists() for name in ("failure.json", "stopped.json")), "interruption")
    start = read(folder/"start.json")
    if mode in FORMAL or folder.name in LIVE.values():
        check(LIVE.get(mode) == folder.name, "slot and mode")
        validate_admission(mode, start.pop("admission", None))
    check((folder/"git_commit.txt").read_text() == revision+"\n" and start ==
          dict(mode=mode, lock=LOCK, revision=revision, seed=42, parent=None, envs=n, rollout=24,
               updates=total), "entry")
    complete = read(folder/"complete.json")
    metrics = read(folder/"metrics.json")
    check((metrics["mode"], metrics["envs"], metrics["updates"]) == (mode, n, total), "mode")
    check(complete["start"] == digest(folder/"start.json") and complete["updates"] == digest(folder/"updates.jsonl")
          and metrics["saved"] == complete["saved"], "run receipt")
    rows = (folder/"updates.jsonl").read_text().splitlines()
    check(len(rows) == total, "update count")
    for i, line in enumerate(rows):
        r = json.loads(line)
        if mode in FORMAL:
            validate_kl(r.get("kl"))
        else:
            check("kl" not in r, "unexpected probe KL")
        check(r["iteration"] == i and r["interactions"] == (i+1)*n*24 and math.isfinite(r["seconds"])
              and r["seconds"] > 0 and r["losses"] and all(math.isfinite(x) for x in r["losses"].values()),
              "update")
    check({f.name for f in folder.glob("step_*")} == {f"step_{i}" for i in schedule(total)}, "slots")
    for it, row in zip(schedule(total), complete["saved"], strict=True):
        step = folder/f"step_{it}"
        check(row == read(step/"receipt.json") and row["iteration"] == it and row["interactions"] == (it+1)*n*24
              and row["checkpoint"] == digest(step/f"model_{it}.pt")
              and row["onnx"] == digest(step/f"model_{it}.onnx") and 0 <= row["max_abs"] <= 1e-4,
              "checkpoint")
    check(any(p.stat().st_size for p in folder.glob("events.out.tfevents.*")), "writer")
    return metrics


def collect(d):
    root = d / "tmp" / CPU
    lines = (root / "parity.log").read_text().splitlines()
    pair, = [json.loads(s.removeprefix("B2 PARITY ")) for s in lines if s.startswith("B2 PARITY ")]
    data = audit(root / "probe", "cpu", ENTRY)
    data.pop("cold_seconds")
    return dict(revision=ENTRY, protocol=LOCK, metrics=data, parity=pair, logs={
        name: digest(root / name) for name in ("run.log", "parity.log", "probe/complete.json",
                                               "probe/metrics.json", "probe/updates.jsonl")})


def validate(x):
    m, pair = x["metrics"], x["parity"]
    check(x["revision"] == ENTRY and x["protocol"] == LOCK
          and (m["mode"], m["envs"], m["updates"]) == ("cpu", 8, 2)
          and m["schedule"] == dict(branches=61, final=29999, simulated=2949120000), "CPU only")
    check(m["ends"] == 579 and 0 <= m["fk_max"] <= 2e-5 and m["contact"]["mj_contacts"] >= 2
          and m["contact"]["slots"] == 1 and 0 <= m["contact"]["returned_hits"] <= 4
          and m["masks"] == dict(bins=50859, bootstrap=[False,True,True,False],
                                 failures=[True,False,True,False]), "physics")
    check([s["iteration"] for s in m["saved"]] == [0,1] and
          all(0 <= s["max_abs"] <= 1e-4 for s in m["saved"]), "actor readback")
    check(math.isclose(m["scale"], .25*m["effort"]/m["kp"]) and
          [s["interactions"] for s in m["saved"]] == [192,384], "controller")
    check(pair["sha256"] == m["saved"][-1]["checkpoint"] and pair["onnx"] == m["saved"][-1]["onnx"]
          and pair["reference"] == "Aeroplane_BR.bvh" and set(pair["engines"]) == {"mj","mx"}, "export")
    for result in pair["engines"].values():
        check(result["steps"] >= 64, "short run")
        for key, limit in (("action_A", 1e-4), ("target_C", m["scale"]*1e-4+1e-7)):
            check(len(result[key]) == 19 and all(0 <= x <= limit for x in result[key]), key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--collect", action="store_true")
    group.add_argument("--seal", nargs=2, metavar=("KEY", "FAILED_ID"))
    args = parser.parse_args()
    if args.collect or args.seal:
        base = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    if args.seal:
        seal(base, *args.seal)
    elif args.collect:
        result = collect(base)
        validate(result)
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        check(digest(RECEIPT) == CPU_SHA, "receipt digest")
        validate(read(RECEIPT))
        print("B2 CPU physics receipt PASS")
