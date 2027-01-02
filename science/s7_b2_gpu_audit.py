"""Read back only the approved B2 probe. No training, dispatch or test rollout."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from s7_b2_audit import audit, read
from s7_b2_gpu import estimate, GPU
from s7_b2_ledger import PROBE_KEY as KEY, check, digest
from s7_mjlab import LOCK, ROOT

REV = "78f1cc31aca5c441cfd009dfafad09379956c277"
JOB = "j0c6b34c14f4148bd"
LEASE = "archive-f59c6195"
RECEIPT = ROOT / "evidence/s7/b2-gpu.json"
SHA256 = "e5d0d453781b954cb19b597e095df84476ae15bbe2547f3106db3693a177b078"


def archived(path):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == SHA256, "B2 GPU archive digest")
    data = json.loads(raw)
    validate(data)
    return data


def timing(metrics, rows, model=GPU):
    check((metrics["mode"], metrics["envs"], metrics["updates"]) == ("gpu-probe", 4096, 6)
          and len(rows) == 6, "GPU probe only")
    for i, row in enumerate(rows):
        check(row["iteration"] == i and row["interactions"] == 98304*(i+1)
              and math.isfinite(row["seconds"]) and row["seconds"] > 0, "measured updates")
    hot = sum(r["seconds"] for r in rows[1:]) / 5
    check(math.isclose(metrics["hot_sps"], 98304/hot)
          and math.isclose(metrics["estimated_compute_seconds"], metrics["cold_seconds"] + hot*29999)
          and 0 < metrics["peak_allocated"] <= metrics["peak_reserved"], "runner rates or memory")
    wall = metrics["wall"]
    check(0 <= wall["card"] <= 7 and len(wall["idle"]) == 2
          and all(s["name"] == model and 0 <= s["used_mib"] < 320
                  and s["processes"] == s["utilization"] == 0 for s in wall["idle"])
          and wall["final_sample"]["name"] == model, "GPU observations")
    expected = estimate(wall["cold_seconds"], wall["hot_seconds"], wall["save_seconds"])
    check(all(wall[k] == v for k, v in expected.items()), "wall-time extrapolation")


def validate(report):
    check(report["revision"] == REV and report["protocol"] == LOCK, "identity")
    meta = report["scheduler"]
    check(meta["job_id"] == JOB and type(meta["exit_code"]) is int and meta["exit_code"] == 0
          and meta["end_ts"] > meta["start_ts"] and meta["peak_vram_gb"] > 0
          and meta["scope"] == "task_pid", "success receipt")
    m, parity = report["metrics"], report["parity"]
    timing(m, report["updates"])
    wall = m["wall"]
    check(wall["card"] == 4 and wall["final_sample"]["processes"] == 1
          and 0 < m["cold_seconds"] <= wall["cold_seconds"]
          and wall["cold_seconds"] + sum(wall["hot_seconds"]) + sum(wall["save_seconds"])
          <= meta["end_ts"] - meta["start_ts"], "probe timing or observations")
    verify_parity(m, parity)
    json.dumps(report, allow_nan=False)


def verify_parity(m, parity):
    axes = read(ROOT / "s7_beyond.json")
    check(parity["reference"] == "Aeroplane_BR.bvh" and parity["order_A"] == axes["policy_joints"]
          and parity["order_C"] == axes["tree_joints"] and set(parity["engines"]) == {"mj","mx"},
          "parity coverage")
    for it, saved, snapshot in zip((0, 5), m["saved"], parity["snapshots"], strict=True):
        check(saved["iteration"] == snapshot["iteration"] == it
              and saved["interactions"] == snapshot["normalizer_count"] == (it+1)*98304
              and snapshot["adam"] == (it+1)*20 and 0 <= snapshot["max_abs"] <= 1e-4
              and 0 <= saved["max_abs"] <= 1e-4 and snapshot["checkpoint"] == saved["checkpoint"]
              and snapshot["onnx"] == saved["onnx"], "checkpoint/ONNX pair")
    check(parity["sha256"] == m["saved"][-1]["checkpoint"]
          and parity["onnx"] == m["saved"][-1]["onnx"], "final probe weights")
    for engine in parity["engines"].values():
        check(engine["steps"] >= 64, "short deployment")
        for k, limit in (("action_A", 1e-4), ("target_C", min(1e-4, m["scale"]*1e-4 + 1e-7))):
            check(len(engine[k]) == 19 and all(type(v) in (int, float) and 0 <= v <= limit
                  for v in engine[k]), k)


def collect(d):
    slot = d / "jobs" / KEY
    lease, = d.glob("lease/*/jobs/" + KEY)
    check(lease == d/"lease"/LEASE/"jobs"/KEY, "scheduled lease")
    meta, = lease.glob("job_meta-*.json")
    log = lease / "run.log"
    check(meta.name == f"job_meta-{JOB}.json" and all(p.resolve() == p for p in (meta, log, slot)),
          "scheduler originals")
    result = read(meta)
    check(result["job_id"] == JOB and type(result["exit_code"]) is int and result["exit_code"] == 0,
          "missing matched success")
    m = audit(slot, "gpu-probe", REV)
    lines = log.read_text().splitlines()
    wall = m["wall"]
    # The original admission logger prints a Python dict in sampling order.
    fields = ("name", "used_mib", "utilization", "processes")
    markers = []
    for sample in wall["idle"]:
        observed = {field: sample[field] for field in fields}
        markers.append(f"B2 IDLE {wall['card']} {observed}")
    markers.append("B2 PASS " + json.dumps(m, sort_keys=True))
    check([line for line in lines if line.startswith(("B2 ", "UNI ", "COLAB "))] == markers
          and not (lease / "failure.json").exists(), "probe log")
    # Use the pinned evaluation code, with CUDA disabled in a separate process.
    tree = d / "external" / REV
    check(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip() == REV
          and not subprocess.check_output(["git", "status", "--porcelain"], cwd=tree), "entry tree")
    out = subprocess.check_output(["bash", "science/s7_cpu.sh", "science/s7_b2_parity.py", str(slot)],
                                  cwd=tree, text=True)
    parity, = [json.loads(x.removeprefix("B2 PARITY ")) for x in out.splitlines() if x.startswith("B2 PARITY ")]
    check(audit(slot, "gpu-probe", REV) == m, "changed during readback")
    files = {k: digest(slot / k) for k in ("start.json", "updates.jsonl", "metrics.json",
                                           "complete.json", "git_commit.txt")}
    files.update(log=digest(log), receipt=digest(meta))
    fields = ("job_id", "exit_code", "start_ts", "end_ts", "peak_vram_gb", "avg_util_pct", "scope")
    return dict(revision=REV, protocol=LOCK, scheduler={k: result[k] for k in fields},
                metrics=m, parity=parity, digests=files,
                updates=[json.loads(line) for line in (slot / "updates.jsonl").read_text().splitlines()])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--collect", action="store_true")
    source.add_argument("--check", type=Path)
    args = cli.parse_args()
    if args.collect:
        data = collect(Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/sci-bench/s7")
        validate(data)
        check(data == archived(RECEIPT), "raw B2 evidence changed")
        print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
    else:
        archived(args.check)
        print("B2 GPU probe receipt PASS")
