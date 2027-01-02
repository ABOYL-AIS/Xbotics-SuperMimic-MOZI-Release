"""S7-B2 formal receipt. Only the fixed final actor and first training clip are played."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from s7_b2_audit import audit, read
from s7_b2_gpu import validate_admission
from s7_b2_ledger import FORMAL_KEY, check, digest, receipts, schedule, validate_kl
from s7_mjlab import LOCK, ROOT
from s7_uni_train import terminal

REV = "93bc7800b45037ae4df61af06883f34d89ec8817"
JOB = "j2fc868630ff44d50"
BATCH = "archive-d73b62e5"
SESSION = "gpuq-archive-b56f5e00"
FIRST = "d9dafdc9c83c1eed103c14421cb56d17a56d70c3b00ac34452fef70d93758540"
PT = "ca5c0d8d7460328338fa3f7759bc6cb68991ff9b731dc00cef78a3f504d1798a"
ONNX = "d741693591b72add2e3558f38b2011a4eae4c4a1b54ba75880a2d2e3399671ff"
ARCHIVE = ROOT / "evidence/s7/b2-final.json"
SHA = "9e0113e9fbd9edfb040d6d23e02dc2ab94973601ee7b9b0fcaa79c525603b3f8"

# Execute with the exact training revision's CPU environment and imports.
PLAY = """
import json, sys, torch
from s7_b2_parity import A, C, D, b, check, compare, digest, parity
b.init_worker()
step = D / "jobs/b2-run4080-42/step_29999"
pt, graph = step/"model_29999.pt", step/"model_29999.onnx"
check([digest(pt), digest(graph)] == sys.argv[1:], "final files")
state = torch.load(pt, map_location="cpu", weights_only=True)
norm = {k: state[k+"_state_dict"]["obs_normalizer.count"].item() for k in ("actor", "critic")}
opt = state["optimizer_state_dict"]
ids = [i for group in opt["param_groups"] for i in group["params"]]
check(len(ids) == len(set(ids)) and set(ids) == set(opt["state"]), "Adam coverage")
steps = [opt["state"][i]["step"].item() for i in ids]
for item in opt["state"].values():
    check(item["exp_avg"].shape == item["exp_avg_sq"].shape and item["exp_avg"].numel()
          and (item["exp_avg_sq"] >= 0).all().item(), "Adam moments")
err = compare(pt, graph, 29999, 4096)
result = parity(pt, graph, 29999, 4096)
result.update(normalizers=norm, adam=steps, max_abs=err, order_A=list(A), order_C=list(C))
print("B2 FINAL", json.dumps(result, sort_keys=True, allow_nan=False))
"""


def originals(d):
    slot = d/"jobs"/FORMAL_KEY
    meta, = receipts(d, FORMAL_KEY)
    folder = d/"lease"/BATCH/"jobs"/FORMAL_KEY/SESSION
    check(meta == folder/"result.json" and meta.resolve() == meta and slot.resolve() == slot
          and not (folder/"failure.json").exists(), "formal receipt")
    result = read(meta)
    terminal(result, JOB, True)
    progress = read(folder/"result.json.progress")
    check(progress == {k: v for k, v in result.items() if k not in ("end_ts", "exit_code")}, "progress")
    metrics = audit(slot, "train4080", REV)
    start = read(slot/"start.json")
    markers = []
    for sample in start["admission"]["idle"]:
        markers.extend([f"B2 DEVICE leaseA {sample['total_mib']}", f"UNI IDLE {sample['name']} {sample['used_mib']} 0"])
    markers.append("B2 PASS " + json.dumps(metrics, sort_keys=True))
    lines = (folder/"run.log").read_text().splitlines()
    check([s for s in lines if s.startswith(("B2 ", "UNI ", "COLAB "))] == markers
          and not any("out of memory" in s.lower() or s.startswith("Traceback ") for s in lines), "formal log")
    files = {k: digest(slot/k) for k in ("start.json", "updates.jsonl", "metrics.json", "complete.json",
                                        "git_commit.txt")}
    files.update({k: digest(folder/k) for k in ("run.log", "result.json", "result.json.progress")})
    event, = slot.glob("events.out.tfevents.*")
    files["tensorboard"] = digest(event)
    return dict(start=start, metrics=metrics, scheduler=result, digests=files)


def summarize(slot):
    lines = (slot/"updates.jsonl").read_bytes().splitlines(keepends=True)
    check(len(lines) == 30000 and hashlib.sha256(b"".join(lines[:6])).hexdigest() == FIRST, "launch receipt")
    curve = []
    for offset in range(0, 30000, 500):
        rows = [json.loads(line) for line in lines[offset:offset+500]]
        for row in rows:
            validate_kl(row["kl"])
        values = [v for row in rows for v in row["kl"]["minibatches"]]
        means = {k: math.fsum(row["losses"][k] for row in rows)/500 for k in ("entropy", "surrogate", "value")}
        curve.append(dict(first=offset, last=offset+499, count=len(values), kl_min=min(values),
                          kl_max=max(values), kl_mean=math.fsum(values)/len(values), losses=means))
    return dict(first_six=FIRST, count=sum(x["count"] for x in curve), curve=curve)


def collect(d):
    tree = d/"external"/REV
    check(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip() == REV
          and not subprocess.check_output(["git", "status", "--porcelain"], cwd=tree), "training tree")
    report = originals(d)
    last = report["metrics"]["saved"][-1]
    check((last["checkpoint"], last["onnx"]) == (PT, ONNX), "fixed endpoint")
    kl = summarize(d/"jobs"/FORMAL_KEY)
    out = subprocess.check_output(["bash", "science/s7_cpu.sh", "-c", PLAY, last["checkpoint"], last["onnx"]],
                                  cwd=tree, text=True)
    pair, = [json.loads(line.removeprefix("B2 FINAL ")) for line in out.splitlines() if line.startswith("B2 FINAL ")]
    check(report == originals(d), "changed during CPU verification")
    return dict(**report, kl=kl, parity=pair)


def validate(report):
    start, m, p = report["start"], report["metrics"], report["parity"]
    meta = report["scheduler"]
    terminal(meta, JOB, True)
    check(meta["scope"] == "task_pid" and meta["peak_vram_gb"] is None
          and 0 <= meta["avg_util_pct"] <= 100, "scheduler scope")
    validate_admission("train4080", start["admission"])
    check(start == dict(mode="train4080", seed=42, parent=None, envs=4096, rollout=24,
                        updates=30000, revision=REV, lock=LOCK, admission=start["admission"])
          and start["admission"]["card"] == 1 and all(m[k] == start[k] for k in ("mode", "envs", "updates")),
          "formal entry")
    kl = report["kl"]
    check(kl["first_six"] == FIRST and kl["count"] == 600000 and len(kl["curve"]) == 60, "KL coverage")
    for i, row in enumerate(kl["curve"]):
        check((row["first"], row["last"], row["count"]) == (i*500, i*500+499, 10000)
              and row["kl_min"] <= row["kl_mean"] <= row["kl_max"]
              and set(row["losses"]) == {"value", "entropy", "surrogate"}, "KL window")
    for it, saved in zip(schedule(30000), m["saved"], strict=True):
        check(saved["iteration"] == it and saved["interactions"] == (it+1)*98304
              and 0 <= saved["max_abs"] <= 1e-4, "saved pair")
    end = m["saved"][-1]
    check(p["sha256"] == end["checkpoint"] == PT and p["onnx"] == end["onnx"] == ONNX
          and p["normalizers"] == dict(actor=2949120000, critic=2949120000)
          and p["adam"] == [600000]*17 and 0 <= p["max_abs"] <= 1e-4, "final actor")
    axes = read(ROOT/"s7_beyond.json")
    check(p["reference"] == "Aeroplane_BR.bvh" and p["order_A"] == axes["policy_joints"]
          and p["order_C"] == axes["tree_joints"] and set(p["engines"]) == {"mj", "mx"}, "training parity")
    check(math.isclose(m["scale"], .25*m["effort"]/m["kp"]), "scale")
    for engine in p["engines"].values():
        check(engine["steps"] == 64, "training steps")
        for key, limit in (("action_A", 1e-4), ("target_C", min(1e-4, m["scale"]*1e-4+1e-7))):
            check(len(engine[key]) == 19 and all(type(v) in (float, int) and 0 <= v <= limit
                  for v in engine[key]), key)
    json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        data = collect(Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7")
        validate(data)
        print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
    else:
        check(digest(ARCHIVE) == SHA, "formal archive digest")
        validate(read(ARCHIVE))
        print("B2 formal training and final actor receipt PASS")
