"""B2 Path A admission and wall-time accounting. No allocation or retry."""
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from s7_b2_ledger import check, schedule
from s7_uni_train import A100, MODEL

GPU = "NVIDIA GeForce RTX 4090"
DIRECT = {"nodeA100": (5, {A100}, 80),
          "node4090": (8, {GPU, GPU + " D", GPU + "D"}, 24)}
LEASED = {host: (8, {"NVIDIA GeForce RTX 4080", "NVIDIA GeForce RTX 4080 SUPER"}, 16)
          for host in ("leaseA", "leaseB")}


def policy(mode, host):
    lease_a = {"leaseA": (4, {"NVIDIA GeForce RTX 4080 SUPER"}, 16)}
    nodes = {"train": DIRECT, "gpu-probe": LEASED, "train4080": lease_a}[mode]
    check(host in nodes, "unapproved server or mode")
    return nodes[host]


def target(mode):
    host = socket.gethostname().split(".")[0]
    if mode in ("gpu-probe", "train4080"):
        # Dispatch pins the container from the owner's scoped 4080 lease.
        check(Path("/.dockerenv").is_file() and re.fullmatch("[a-f0-9]{12}", host)
              and host == os.environ.get("AIS242_B2_CONTAINER"), "unbound lease container")
        host = os.environ.get("AIS242_B2_SERVER")
    else:
        check(not Path("/.dockerenv").exists(), "direct host only")
    count, _, _ = policy(mode, host)
    card = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    check(re.fullmatch("[0-9]", card) and int(card) < count, "one physical GPU")
    return host, card


def physical_id(card):
    # Only compare in memory. Do not write device identifiers to the ledger.
    value = subprocess.check_output(["nvidia-smi", "-i", card, "--query-gpu=uuid",
                                     "--format=csv,noheader"], text=True).strip()
    check(re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value),
          "physical GPU identity")
    return value[4:].lower()


def sample(card):
    def query(fields):
        return subprocess.check_output(["nvidia-smi", "-i", card, fields,
                                        "--format=csv,noheader,nounits"], text=True).strip()
    name, total, used, busy = query("--query-gpu=name,memory.total,memory.used,utilization.gpu").split(", ")
    processes = query("--query-compute-apps=pid").splitlines()
    return dict(name=name if MODEL.fullmatch(name) else "unknown", total_mib=int(total),
                used_mib=int(used), utilization=int(busy), processes=len(processes))


def eligible(mode, host, s):
    _, names, gib = policy(mode, host)
    return (s["name"] in names and gib*1024-128 <= s["total_mib"] <= gib*1024
            and 0 <= s["used_mib"] < 320 and s["utilization"] == 0 and s["processes"] == 0)


def validate_admission(mode, record):
    check(type(record) is dict and set(record) == {"host", "card", "idle"}, "admission")
    host, card, idle = record["host"], record["card"], record["idle"]
    check(type(card) is int and 0 <= card < policy(mode, host)[0] and type(idle) is list
          and len(idle) == 2, "device or samples")
    numbers = {"total_mib", "used_mib", "utilization", "processes"}
    for s in idle:
        check(type(s) is dict and set(s) == numbers | {"name"}
              and all(type(s[k]) is int for k in numbers) and eligible(mode, host, s)
              and (s["name"], s["total_mib"]) == (idle[0]["name"], idle[0]["total_mib"]), "idle sample")


def exclusive(mode, cuda):
    host, card = target(mode)
    observations = []
    identity = physical_id(card)
    for i in range(2):
        if i:
            time.sleep(2)
        s = sample(card)
        print("B2 DEVICE", host, s["total_mib"], flush=True)
        if not eligible(mode, host, s) or (i and any(s[k] != observations[0][k] for k in ("name", "total_mib"))):
            fields = {k: s[k] for k in ("name", "used_mib", "utilization", "processes")}
            print("UNI IDLE_REJECT", json.dumps(dict(fields, sample=i+1), sort_keys=True), flush=True)
            raise ValueError("not an idle exclusive B2 device")
        observations.append(s)
        print("UNI IDLE", s["name"], s["used_mib"], s["utilization"], flush=True)
    check(physical_id(card) == identity and cuda.device_count() == 1, "physical GPU changed")
    props = cuda.get_device_properties(0)
    check(str(props.uuid).removeprefix("GPU-").lower() == identity and props.name == observations[0]["name"],
          "CUDA device mismatch")
    result = dict(host=host, card=int(card), idle=observations)
    validate_admission(mode, result)
    return result


if __name__ == "__main__":
    target(sys.argv[1])


def estimate(cold, hot, saves):
    # The first completed update includes initialization. Charge each of the
    # 61 saves separately, never extrapolate the probe's two-in-six cadence.
    check(len(hot) == 5 and len(saves) == 2 and
          all(math.isfinite(t) and t > 0 for t in [cold, *hot, *saves]), "probe durations")
    interval = sum(hot) / len(hot)
    saving = len(schedule(30000)) * sum(saves) / len(saves)
    return dict(hot_sps=4096*24/interval, estimated_save_seconds=saving,
                estimated_wall_seconds=cold + 29999*interval + saving,
                sensitivity_seconds=[cold + 29999*t + saving for t in (min(hot), max(hot))])
