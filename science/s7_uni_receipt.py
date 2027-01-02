"""Offline S7-B preflight records. No evaluation, training or dispatch."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent/"evidence/s7"
CPU = "f90c7a10ba540cd00c739cce33fd9008cf8b5a0a"
GPU = "fa8243ee71b922e61cf164f188d10ed765c28f56"
PROBES = {
    "uni-a": ("jb6afb41a9a484d5f", "InvalidCxxCompiler"),
    "uni-b": ("jb9050329c6544bcc", "omp.h"),
    "uni-c": ("j9075f94b3fe54942", "No such file or directory: 'openssl'"),
    "uni-d": ("j731a7ebe04114ad7", None),
}
RESUMES = {
    "uni-e": ("jbb6f6a4f82874356", "f91a862cf5e7d052c591e7c6bd1d7cae0daee783"),
    "uni-f": ("jd92bcc4b47ef4a53", "62518b41835137112113f9bee4a846ed52042e51"),
}
A100_JOB = "j7a73e08eac6f4475"
A100_REV = "859e7deb53083004394d7dea72cd44facabff1bd"


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def check(report, gpu):
    n = 4096 if gpu else 4
    if (report["seed"]!=20261229 or report["backend"]!=("mjwarp" if gpu else "mujoco")
            or report["compile"] is not gpu or report["envs"]!=n or report["steps"]!=15*n
            or report["updates"]!=2 or not 0<report["train_with_init"]<report["wall"]<math.inf
            or report["ema_changes"]<=0 or report["scale"]!=0.051172214688845225
            or (gpu and not report["peak_bytes"]>0)):
        raise ValueError("probe configuration or endpoint")
    for module,counts in (("pi",(15,21)),("wm",(2,12))):
        muon,adam = report[module]["muon"],report[module]["adam"]
        if (len(muon),len(adam))!=counts or len(set(muon+adam))!=sum(counts):
            raise ValueError("optimizer split")


def raw(d,rev):
    if (d/"git_commit.txt").read_text().strip()!=rev:
        raise ValueError("probe revision")
    report = json.loads((d/"result-probe.json").read_bytes())
    check(report,rev!=CPU)
    names = ["git_commit.txt","ckpt_000002.pt","goals.npy","ema.pt","ema.onnx","result-probe.json"]
    if rev==CPU:
        names.insert(2,"last.pt")
        names.append("run.log")
    if (d/"done.sha256").read_bytes()!="".join(f"{sha(d/n)}  {n}\n" for n in names).encode():
        raise ValueError("manifest mismatch")
    if report["onnx"]!=sha(d/"ema.onnx") or report["ref"]!=sha(d/"ema.pt"):
        raise ValueError("export digest mismatch")
    return report


def collect():
    root = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    cpu = root/"external"/("cpu-"+CPU)
    if raw(cpu,CPU)!=json.loads((BASE/"uni-cpu.json").read_bytes()):
        raise ValueError("CPU evidence drift")
    attempts = {}
    for name,(job,error) in PROBES.items():
        meta, = (root/"lease").glob(f"*/jobs/{name}/gpuq-*/result.json")
        result = json.loads(meta.read_bytes())
        path = meta.parent/"run.log"
        text = path.read_text()
        if (result["job_id"]!=job or type(result["exit_code"]) is not int
                or result["exit_code"]!=int(error is not None)
                or (error or "UNI PROBE 61440 ") not in text):
            raise ValueError(name)
        d = meta.parents[3]/name
        attempts[name] = dict(job=job,rc=result["exit_code"],log=sha(path),receipt=sha(meta),
                              revision=(d/"git_commit.txt").read_text().strip())
    d, = (root/"lease").glob("*/uni-d")
    gpu = raw(d,GPU)
    return dict(attempts=attempts,report=gpu,last=sha(d/"last.pt"),cpu_manifest=sha(cpu/"done.sha256"),
                gpu_manifest=sha(d/"done.sha256"))


def sampling_oom(d, log, revision, source):
    # The two original processes did not print counters. The archived entry
    # asserts (iteration, sim_steps, replay size) == (2, 61440, 0) after load
    # and before the only call to train. Require the exact source and frames.
    if sha(source)!="21b9968591234462a651d2f3db681e424df668d3235e7b1cb868fe2198f80a67":
        raise ValueError("unknown restore assertion")
    if (any((d/name).exists() for name in ("done.sha256","last.pt","resume.json"))
            or any(d.glob("ckpt_*.pt*")) or "CHECKPOINT " in log or "UNI RESUME" in log):
        raise ValueError("unexpected output from failed resume")
    stack = ["Traceback (most recent call last):",
             f'/external/{revision}/science/s7_uni.py", line 260, in resume_probe',
             "result = learner.train(", 'learner.py", line 2381, in train',
             "self.collect(collect_steps)", 'learner.py", line 911, in collect',
             "step_state = self.env.step(action)", 'backend.py", line 2479, in _execute_device_steps',
             "RuntimeError: Graph launch error: Warp CUDA error 2: out of memory (in function wp_cuda_graph_launch,"]
    for marker in stack:
        if log.count(marker)!=1:
            raise ValueError("unconfirmed sampling failure: "+marker)
        log = log.split(marker, 1)[1]


def cold():
    root = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    parent = json.loads((BASE/"uni-gpu.json").read_bytes())["last"]
    summaries = {}
    for name,(job,revision) in RESUMES.items():
        meta, = (root/"lease").glob(f"*/jobs/{name}/gpuq-*/result.json")
        result = json.loads(meta.read_bytes())
        path = meta.parent/"run.log"
        log = path.read_text()
        d = meta.parents[3]/name
        rc = result["exit_code"]
        if (result["job_id"]!=job or type(rc) is not int or rc!=1
                or sha(d.parent/"uni-d/last.pt")!=parent
                or (d/"git_commit.txt").read_text().strip()!=revision
                or ("process allocator: expandable_segments:True" in log)!=(name=="uni-f")):
            raise ValueError("cold probe identity")
        row = dict(job=job,revision=revision,rc=rc,log=sha(path),receipt=sha(meta),parent=parent)
        sampling_oom(d,log,revision,root/"external"/revision/"science/s7_uni.py")
        row["error"] = "out of memory"
        if row!=json.loads((BASE/"uni-resume.json").read_bytes())[name]:
            raise ValueError("historical receipts changed")
        summaries[name] = row
    return summaries


def check_restore(row):
    parent = json.loads((BASE/"uni-gpu.json").read_bytes())["last"]
    report = row["report"]
    a,b = report["timing"]
    if (row["job"]!=A100_JOB or row["revision"]!=A100_REV or type(row["rc"]) is not int
            or row["rc"]!=0 or row["loaded"]!=[2,61440,0] or report["parent"]!=parent
            or report["warmup"]!=40960 or report["additional"]!=143360
            or a[:2]!=[6,143360] or b[:2]!=[12,204800] or not 0<a[2]<b[2]<math.inf
            or report["seconds_with_checkpoint"]!=b[2]-a[2]
            or report["rate"]!=61440/(b[2]-a[2]) or not 0<report["peak_bytes"]<80*1024**3):
        raise ValueError("cold timing or budget")


def a100():
    root = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    meta, = (root/"lease").glob("*/jobs/uni-g/job_meta-*.json")
    result = json.loads(meta.read_bytes())
    d = meta.parents[2]/"uni-g"
    path = meta.parent/"run.log"
    lines = path.read_text().splitlines()
    files = ["git_commit.txt","last.pt","ckpt_000006.pt","ckpt_000012.pt","resume.json"]
    manifest = "".join(f"{sha(d/f)}  {f}\n" for f in files)
    report = json.loads((d/"resume.json").read_bytes())
    if (manifest.encode()!=(d/"done.sha256").read_bytes()
            or report["parent"]!=sha(d.parent/"uni-d/last.pt") or report["last"]!=sha(d/"last.pt")
            or result["end_ts"]<=result["start_ts"] or "Traceback (most recent call last):" in lines):
        raise ValueError("cold checkpoint or receipt mismatch")
    stamps = [s for s in lines if s.startswith(("UNI ","CHECKPOINT "))]
    if (sum(s.startswith("PROBE IDLE NVIDIA A100 80GB PCIe, ") for s in lines)!=2
            or stamps!=["UNI LOADED 2 61440 0", *["CHECKPOINT "+str(t) for t in report["timing"]],
                        "UNI SAVED 6 143360 6", "UNI SAVED 12 204800 12", "UNI RESUME "+str(report["rate"])]):
        raise ValueError("restore, replay or EMA checkpoint markers")
    row = dict(job=result["job_id"],revision=(d/"git_commit.txt").read_text().strip(),
               rc=result["exit_code"],log=sha(path),receipt=sha(meta),manifest=sha(d/"done.sha256"),
               loaded=[int(x) for x in stamps[0].split()[2:]],report=report)
    check_restore(row)
    return row


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect",action="store_true")
    parser.add_argument("--cold",action="store_true")
    parser.add_argument("--a100",action="store_true")
    args = parser.parse_args()
    if args.a100:
        print(json.dumps(a100(),indent=2,sort_keys=True,allow_nan=False))
    elif args.cold:
        print(json.dumps(cold(),indent=2,sort_keys=True,allow_nan=False))
    elif args.collect:
        print(json.dumps(collect(),indent=2,sort_keys=True,allow_nan=False))
    else:
        if (sha(BASE/"uni-resume.json")!="0f3e0c75d0aa467ae3c028fb2e3e1cf6b9ffe51cebb499e4e303c259a8c71d8a"
                or sha(BASE/"uni-cpu.json")!="02e652eda308905698c0e6acec9f3433cb9bb8cedfb34020eef58d9e8bc45a9f"
                or sha(BASE/"uni-gpu.json")!="93f719f7ded39ccf8513c0d3a1862dfae3d40663b9aa10873ab3644db7702086"):
            raise ValueError("archived probe inputs changed")
        cpu = json.loads((BASE/"uni-cpu.json").read_bytes())
        check(cpu,False)
        bundle = json.loads((BASE/"uni-gpu.json").read_bytes())
        gpu = bundle["report"]
        check(gpu,True)
        for name,(job,error) in PROBES.items():
            attempt = bundle["attempts"][name]
            if attempt["job"]!=job or attempt["rc"]!=int(error is not None):
                raise ValueError("probe attempt")
        if any(cpu[k]!=gpu[k] for k in ("pi","wm","scale","seed")):
            raise ValueError("module mismatch")
        if sha(BASE/"uni-a100.json")!="e31460fb1eaba3b7bb9007f5e5a496ec328167eda91b2e6fe98a17c061044572":
            raise ValueError("changed Uni cold restore")
        check_restore(json.loads((BASE/"uni-a100.json").read_bytes()))
        print("Uni two-update probe and A100 cold restore OK. Both leaseB OOMs retained.")
