"""Read-only SM-512 train-side GPU probe audit. No simulator or scheduler dispatch."""
import hashlib
import json
import os
from pathlib import Path
import sys

import s7_sm512 as sm

HERE = Path(sm.__file__).resolve().parent
ARCHIVE = HERE/"evidence/s7/sm512-gpu.json"
REV = "aebdb28795407c2b99b9689a67b447e229d8d939"
JOB = "jf965cb446bd64174"
MANIFEST = "760d97527db19dc7017aef075b5bf95c6fe5146c7499b795edc42b70d9fdd84e"
LOG = "888ff7fdf246e17b5a22e52e370dfbf5542cd8970e48ecb35cb5daea0beb7074"
META = "57a720c528a8f630d9ea47f5c1068bdd7c8dee47ed2f7db82e17dd8f33ad2878"
FILES = ("git_commit.txt","latest.pt","policy.onnx","train.jsonl","probe.json","reference.pt")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def validate(data):
    meta = data["scheduler"]
    if (meta["job_id"] != JOB or meta["exit_code"] != 0 or data["run_log"] != LOG
            or sha(json.dumps(meta).encode()) != META):
        raise ValueError("scheduler receipt")
    files = data["files"]
    manifest = "".join(f"{files[name]}  {name}\n" for name in FILES)
    if set(files) != set(FILES) or sha(manifest.encode()) != MANIFEST:
        raise ValueError("six-file receipt")
    job = sm.budget(20261229, True)
    row = data["training"]
    if (data["job"] != job or data["revision"] != REV
            or files["git_commit.txt"] != sha((REV+"\n").encode())
            or row["step"] != 128 or row["transitions"] != 2048*128
            or sha((json.dumps(row)+"\n").encode()) != files["train.jsonl"]):
        raise ValueError("identity or accounting")
    ref = json.loads((HERE/"s7locks/train.json").read_bytes())[0]
    if data["train_ref"] != ref["npz"] or ref["split"] != "train":
        raise ValueError("reference")
    base = json.loads(ARCHIVE.with_name("device.json").read_bytes())["reports"]["sm/first"]
    spec = sm.spec()
    shape = {k:spec[k] for k in ("motion","decoder","critic","history","privileged_head")}
    # Reconstruct the original probe.json including the previously frozen task.
    proof = dict(git_commit=REV, job=job, motion=base["motion"], onnx=files["policy.onnx"],
                 reference=files["reference.pt"], shapes=shape, signature=base["task"])
    if (data["shapes"] != shape or sha(json.dumps(proof,sort_keys=True).encode()) != files["probe.json"]
            or data["adam_steps"] != [23,460,230] or data["optimizer_sizes"] != [24,2,9,1,12,2]):
        raise ValueError("training contract or updates")
    if set(data["parity"]) != {"mj","mx"}:
        raise ValueError("engine coverage")
    for result in data["parity"].values():
        if (result["steps"] != 64 or not 0 <= result["action_max_abs"] <= 1e-4
                or not 0 <= result["target_max_abs"] <= 1.1e-4):
            raise ValueError("export parity")


def collect():
    d = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    folder = d/"jobs"/("sm512-probe-"+REV)
    base, = (d/"lease").glob("*/jobs/"+folder.name)
    meta, = base.glob("job_meta-*.json")
    receipt = (base/"receipt.txt").read_bytes()
    if (meta.name != f"job_meta-{JOB}.json" or sm.digest(meta) != META
            or sha(receipt) != MANIFEST or (folder/"done.sha256").read_bytes() != receipt
            or sm.digest(base/"run.log") != LOG):
        raise ValueError("raw receipt")
    files = {}
    for name in FILES:
        with (folder/name).open("rb") as stream:
            files[name] = hashlib.file_digest(stream,"sha256").hexdigest()
    if "".join(f"{files[name]}  {name}\n" for name in FILES).encode() != receipt:
        raise ValueError("raw digest")
    for name in ("s7_sm512.py","s7_sm512.sh","s7_sm512.json"):
        if sm.digest(HERE/name) != sm.digest(d/"external"/REV/"science"/name):
            raise ValueError("entry mismatch")
    report = json.loads((folder/"probe.json").read_bytes())
    row, = (folder/"train.jsonl").read_text().splitlines()
    train, rows, _ = sm.setup(d)
    import torch
    torch.set_num_threads(1)
    state = torch.load(folder/"latest.pt",map_location="cpu",mmap=True,weights_only=False)
    if state["id"] != ("s7-sm512",20261229,REV,sm.spec()["train"]) or state["step"] != 128:
        raise ValueError("checkpoint identity")
    sizes = sm.shapes(*state["models"][:2])
    if sizes != report["shapes"]:
        raise ValueError("live vs saved shapes")
    steps, counts = [], []
    for i,opt in enumerate(state["opts"]):
        values = list(opt["state"].values())
        counts.append(len(values))
        if i%2 == 0:
            step, = {float(v["step"]) for v in values}
            steps.append(step)
        elif not all(torch.isfinite(v["momentum_buffer"]).all() and
                     torch.count_nonzero(v["momentum_buffer"]) for v in values):
            raise ValueError("momentum")
    return dict(revision=report["git_commit"],job=report["job"],files=files,
                scheduler=json.loads(meta.read_bytes()),run_log=LOG,training=json.loads(row),
                train_ref=rows[0]["npz"],shapes=sizes,optimizer_sizes=counts,adam_steps=steps,
                parity=sm.parity(train,rows,folder))


if __name__ == "__main__":
    if sys.argv[1:] == ["--collect"]:
        data = collect()
        validate(data)
        print("SM512 RECEIPT",json.dumps(data,allow_nan=False))
    elif not sys.argv[1:]:
        validate(json.loads(ARCHIVE.read_bytes()))
        print("SM-512 GPU probe and train-side parity OK")
    else:
        raise SystemExit("expected --collect or no arguments")
