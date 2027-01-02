"""Fail-closed checks for the six S7-A uninterrupted endpoints. No job submission."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path

from s7_train import PLAN, budget

REV = "a1a16b6f523e3735b68edebb8f0fc6d0b644963b"
JOBS = {
    "ppo-42": "jf84b439746f140c8",
    "ppo-123": "j591219c6fbdd4473",
    "ppo-456": "jbddb0f80325946ca",
    "sm-42": "jcb9ec36887634b25",
    "sm-123": "j28b7855aa93146b6",
    "sm-456": "j6a389e1a7c04415a",
}
FILES = ("git_commit.txt","latest.pt","policy.onnx","train.jsonl")
INITIAL = "j9075ca1fc4c747bd"
ARCHIVE = "688910e4984185b6950e5f3c025049344fbf35aa9fb322e5fcba4459e59d9bda"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def zero_attempt(root):
    d = root/"interruptions"/INITIAL
    manifest = d/"archive.sha256"
    if digest(manifest)!=ARCHIVE:
        raise ValueError("initial OOM manifest")
    for line in manifest.read_text().splitlines():
        sha,name = line.split("  ")
        if digest(d/name)!=sha:
            raise ValueError("initial OOM archive")
    result = json.loads((d/"result.json").read_bytes())
    accounting = json.loads((d/"accounting.json").read_bytes())
    if (result["job_id"]!=INITIAL or result["exit_code"]!=1 or
            (d/"ppo-42/git_commit.txt").read_text().strip()!=REV or
            accounting["valid_interactions"]!=0 or accounting["discarded_interactions"]!=0 or
            accounting["last_checkpoint"] is not None or any((d/"ppo-42"/n).exists() for n in FILES[1:])):
        raise ValueError("expected zero-step initialization failure")
    return dict(id=INITIAL,archive=ARCHIVE,accounting=accounting)


def journal(job, raw, log, complete=True):
    if not raw.endswith(b"\n"):
        raise ValueError("partial log row")
    rows = [json.loads(line) for line in raw.splitlines()]
    lines = log.splitlines()
    starts = [json.loads(line.removeprefix("S7 BEGIN ")) for line in lines if line.startswith("S7 BEGIN ")]
    printed = [ast.literal_eval(line) for line in lines if line.startswith("{'step':")]
    if starts != [dict(job=job,start=0,boundary=None)] or rows != printed:
        raise ValueError("interruption or raw log mismatch")
    return check_rows(job, rows, complete)


def check_rows(job, rows, complete=True):
    ppo = job["arm"]=="ppo"
    interval = 384 if ppo else 128
    last = 0
    for i,row in enumerate(rows,1):
        step = i*interval
        if (step>job["steps"] or row["step"]!=step or row["transitions"]!=step*job["envs"]
                or not last<row["seconds"]<math.inf or (ppo and row["adam"]!=step//24*20)):
            raise ValueError("budget, time, optimizer or step sequence")
        last = row["seconds"]
    if not rows or (complete and rows[-1]["transitions"]!=job["transitions"]):
        raise ValueError("incomplete journal")
    return rows[-1]


def endpoint(root,key):
    job_id = JOBS[key]
    arm,seed = key.split("-")
    job = budget(arm,int(seed))
    folder = root/"jobs"/key
    queue = key+"-r1" if key=="ppo-42" else key
    logs, = (root/"lease").glob("*/jobs/"+queue)
    meta, = [*logs.glob("job_meta-*.json"),*logs.glob("gpuq-*/result.json")]
    result = json.loads(meta.read_bytes())
    if (result["job_id"]!=job_id or type(result["exit_code"]) is not int or result["exit_code"]!=0
            or result["end_ts"]<=result["start_ts"] or
            (folder/"git_commit.txt").read_bytes()!=(REV+"\n").encode()):
        raise ValueError("missing matched success")
    if any(p.resolve()!=p or not p.stat().st_size for p in [folder/f for f in (*FILES,"done.sha256")]):
        raise ValueError("invalid job files")
    expected = "".join(f"{digest(folder/f)}  {f}\n" for f in FILES).encode()
    if (folder/"done.sha256").read_bytes()!=expected or (logs/"receipt.txt").read_bytes()!=expected:
        raise ValueError("four-file receipt mismatch")
    last = journal(job,(folder/"train.jsonl").read_bytes(),(meta.parent/"run.log").read_text())
    return dict(job=job,job_id=job_id,policy=digest(folder/"policy.onnx"),git_commit=REV,
                interruptions=[zero_attempt(root)] if key=="ppo-42" else [],
                receipt=digest(meta),log=digest(meta.parent/"run.log"),manifest=digest(folder/"done.sha256"),
                seconds=last["seconds"],interactions_per_second=job["transitions"]/last["seconds"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("key",choices=sorted(JOBS))
    parser.add_argument("mode",choices=("preflight","evaluate","verify"))
    args = parser.parse_args()
    from s7_eval import D, b, diagnostics, inputs, verify_trials
    # Keep the controlled population separate from the earlier LAFAN1 endpoints.
    arm = args.key.split("-")[0]
    receipts = {k:endpoint(D,k) for k in JOBS if k.startswith(arm+"-")}
    receipt = receipts[args.key]
    print(json.dumps(receipt,sort_keys=True),flush=True)
    seed = receipt["job"]["seed"]
    policy = D/"jobs"/args.key/"policy.onnx"
    plan, rows = inputs()
    key = "control_"+args.key
    dest = D/("eval-"+key)
    actor = b.SuperMimicOnnxBundle(policy,b.ROOT/rows[0]["file"])
    b.contract(actor,"PGA")
    if b.sha(policy)!=receipt["policy"] or seed not in plan["seeds"]:
        raise ValueError("endpoint changed")
    if args.mode=="preflight":
        return
    if args.mode=="verify":
        verify_trials(rows,dest,{seed:policy},531826)
        if (diagnostics(dest,rows,seed)!=json.loads((dest/"survivors.json").read_bytes())
                or receipt!=json.loads((dest/"endpoint.json").read_bytes())):
            raise ValueError("survivor or endpoint disagreement")
        print("S7 VERIFIED",key,PLAN)
    else:
        b.run(dest,{seed:policy},rows=rows)  # exclusive directory creation
        b.save(dest/"survivors.json",diagnostics(dest,rows,seed))
        b.save(dest/"endpoint.json",receipt)


if __name__=="__main__":
    main()
