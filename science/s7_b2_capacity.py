"""Read-only receipt for the single leaseA six-update capacity probe."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess

from s7_b2_audit import audit, read
from s7_b2_gpu import validate_admission
from s7_b2_gpu_audit import timing, verify_parity
from s7_b2_ledger import CAPACITY_KEY as KEY, check, digest, receipts
from s7_mjlab import LOCK, ROOT
from s7_uni_train import terminal

REV = "82e970c38b58fbe9c969a79d48a6bbb2b66325da"
JOB = "j0f9d3adb5e5944c3"
BATCH = "archive-9d08d8b5"
SESSION = "gpuq-archive-9a67b144"
MODEL = "NVIDIA GeForce RTX 4080 SUPER"
ARCHIVE = ROOT / "evidence/s7/b2-4080.json"
SHA = "1883072c81c53c5603b1f9405c3bb6d7a56d5ca90b5752a2a9ccc5980e55ac9e"


# This probe did not enable the formal KL observer. Preserve what can actually
# be read: the pinned schedule, Adam counts (in parity), and six logged LRs.
READ_LR = """
import json, sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from s7_b2_train import unitree_g1_tracking_ppo_runner_cfg
a = unitree_g1_tracking_ppo_runner_cfg().algorithm
events = EventAccumulator(sys.argv[1]).Reload()
print("B2 LR", json.dumps(dict(epochs=a.num_learning_epochs, batches=a.num_mini_batches,
      schedule=a.schedule, desired_kl=a.desired_kl, kl_tags=[k for k in events.Tags()["scalars"] if "kl" in k.lower()],
      lr=[[e.step, e.value] for e in events.Scalars("Loss/learning_rate")])))
"""


def validate(report):
    check(report["revision"] == REV and report["protocol"] == LOCK, "identity")
    meta = report["scheduler"]
    terminal(meta, JOB, True)
    check(meta["scope"] == "task_pid" and meta["peak_vram_gb"] is None, "container PID scope")
    m, wall = report["metrics"], report["metrics"]["wall"]
    timing(m, report["updates"], MODEL)
    check(len(report["updates"]) == 6 and all("kl" not in r for r in report["updates"]), "probe schema")
    validate_admission("gpu-probe", {k: wall[k] for k in ("host", "card", "idle")})
    check(wall["host"] == "leaseA" and wall["card"] == 1 and wall["final_sample"]["processes"] == 1
          and wall["final_sample"]["total_mib"] == 16376 and 0 < m["cold_seconds"] <= wall["cold_seconds"]
          and wall["cold_seconds"] + sum(wall["hot_seconds"]) + sum(wall["save_seconds"])
          <= meta["end_ts"] - meta["start_ts"], "probe timing or observations")
    lr = report["adaptive_lr"]
    check((lr["epochs"], lr["batches"], lr["schedule"], lr["desired_kl"], lr["kl_tags"]) ==
          (5, 4, "adaptive", .01, []) and len(lr["lr"]) == 6 and
          all(step == i and math.isfinite(v) and v > 0 for i, (step, v) in enumerate(lr["lr"])),
          "adaptive LR coverage")
    memory = report["memory"]
    check(memory["max_processes"] == 1 and min(memory["board_samples"], memory["process_samples"]) > 0
          and m["peak_reserved"] < memory["process_mib"] * 2**20 < 16376 * 2**20
          and 0 < memory["board_mib"] < 16376, "capacity")
    verify_parity(m, report["parity"])
    json.dumps(report, allow_nan=False)


def archived():
    check(digest(ARCHIVE) == SHA, "4080 archive digest")
    data = read(ARCHIVE)
    validate(data)
    return data


def originals(d):
    slot = d/"jobs"/KEY
    meta, = receipts(d, KEY)
    log = meta.parent/"run.log"
    check(meta == d/"lease"/BATCH/"jobs"/KEY/SESSION/"result.json"
          and all(p.resolve() == p for p in (slot, meta, log))
          and not (meta.parent/"failure.json").exists(), "4080 receipt path")
    result = read(meta)
    terminal(result, JOB, True)
    metrics = audit(slot, "gpu-probe", REV)
    start = read(slot/"start.json")
    check(all(metrics["wall"][k] == v for k, v in start["admission"].items()), "admission")
    markers = []
    for s in start["admission"]["idle"]:
        markers.extend([f"B2 DEVICE leaseA {s['total_mib']}", f"UNI IDLE {MODEL} {s['used_mib']} 0"])
    markers.append("B2 PASS " + json.dumps(metrics, sort_keys=True))
    check([s for s in log.read_text().splitlines() if s.startswith(("B2 ", "UNI ", "COLAB "))] == markers,
          "4080 log")
    files = {k: digest(slot/k) for k in ("start.json", "updates.jsonl", "metrics.json",
                                        "complete.json", "git_commit.txt")}
    files.update({k: digest(meta.parent/k) for k in ("run.log", "result.json", "board.csv", "process-mib.csv")})
    event, = slot.glob("events.out.tfevents.*")
    files["tensorboard"] = digest(event)
    return metrics, result, files


def collect(d):
    slot = d/"jobs"/KEY
    m, meta, files = originals(d)
    path = d/"lease"/BATCH/"jobs"/KEY/SESSION
    board = list(csv.reader((path/"board.csv").read_text().splitlines()))
    procs = list(csv.reader((path/"process-mib.csv").read_text().splitlines()))
    memory = dict(board_samples=len(board), process_samples=len(procs),
                  board_mib=max(int(r[1]) for r in board), process_mib=max(int(r[2]) for r in procs),
                  max_processes=max(int(r[1]) for r in procs))
    tree = d/"external"/REV
    check(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip() == REV
          and not subprocess.check_output(["git", "status", "--porcelain"], cwd=tree), "entry tree")
    out = subprocess.check_output(["bash", "science/s7_cpu.sh", "science/s7_b2_parity.py", str(slot)],
                                  cwd=tree, text=True)
    pair, = [json.loads(x.removeprefix("B2 PARITY ")) for x in out.splitlines() if x.startswith("B2 PARITY ")]
    out = subprocess.check_output(["bash", "science/s7_cpu.sh", "-c", READ_LR, str(slot)], cwd=tree, text=True)
    lr, = [json.loads(x.removeprefix("B2 LR ")) for x in out.splitlines() if x.startswith("B2 LR ")]
    check(originals(d) == (m, meta, files), "changed during readback")
    return dict(revision=REV, protocol=LOCK, scheduler=meta, memory=memory, adaptive_lr=lr, metrics=m, parity=pair, digests=files,
                updates=[json.loads(line) for line in (slot/"updates.jsonl").read_text().splitlines()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        data = collect(Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7")
        validate(data)
        print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
    else:
        archived()
        print("B2 4080 capacity receipt PASS")
