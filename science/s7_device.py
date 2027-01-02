"""Check train-only GPU acceptance offline, or reconstruct the bundle on NFS."""
import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path

from s7_lock import DEST, HERE, encode, sha
from s7_tables import read_plan

REV = "c9c9215ebdde16013bc2eb13333ba94786232cc2"
JOB = "j843218240ebc4c8e"
FAILED = "ffa212353237acbcadad72545a6cd89b352ce080"
ARCHIVE = HERE/"evidence/s7/device.json"
LABEL = "device-parity"
RECEIPT = "9c04ce71e2d5105f369887ebba57197b9285852ac428ecd10f5a45f2734c0538"
FIX = "031f188801734b2efd51bde970ad55127907ce8f"
FIX_JOB = "je565f8730fea407d"
FIX_RECEIPT = "3906784d43b0d766ca03b831888504febe5d8ee9df010a4de1f5254e656ac7ac"
FIX_ARCHIVE = ARCHIVE.with_name("resume.json")


def source(d, revision, job, rc):
    base, = (d/"lease").glob("*/jobs/probe-"+revision)
    meta = json.loads((base/f"job_meta-{job}.json").read_bytes())
    raw = (base/"run.log").read_bytes()
    if meta["job_id"] != job or meta["exit_code"] != rc:
        raise ValueError("scheduler receipt")
    return dict(id=job, rc=rc, revision=revision, log=sha(raw),
                peak_gib=meta["peak_vram_gb"],
                seconds=meta["end_ts"]-meta["start_ts"],
                times=re.findall(r"^real\s+(\d+m\d+\.\d+s)$",raw.decode(),re.M))


def postcheck(d, root):
    # This one failed wrapper is historical evidence only. Never alter its
    # status or use a recovery path for a formal endpoint.
    job = root.parent/"jobs"/root.name
    meta = job/f"job_meta-{FIX_JOB}.json"
    raw = (job/"run.log").read_bytes()
    log = (d/"resume-recovery.log").read_bytes()
    files = [root/"done.sha256",job/"run.log",meta]
    checks = [sha(p.read_bytes()) for p in files]
    segments = re.findall(rb"^PROBE PASS (\w+ \w+) ",raw,re.M)
    if ((job/"receipt.txt").exists() or (d/"resume-recovery.rc").read_bytes()!=b"0\n"
            or (d/"resume-recovery.git_commit.txt").read_text().strip()!=FIX
            or segments != [b"ppo first",b"ppo resume",b"sm first",b"sm resume"]
            or not raw.rstrip().endswith(b"s7_probe.sh: line 43: GPUQ_OUTPUT: unbound variable")
            or checks != [line.split()[0].decode() for line in log.splitlines()[:3]]
            or (root/"done.sha256").read_bytes()+b"POSTCHECK OK\n" not in log
            or sha((d/"releases"/FIX/"SHA256SUMS").read_bytes())!=(root/"source.sha256").read_text().split()[0]):
        raise ValueError("missing independent postcheck")
    return dict(rc=0,log=sha(log),meta=checks[2],failure="GPUQ_OUTPUT unset on receipt copy")


def collect(fixed=False):
    rev, job, label = (FIX,FIX_JOB,"resume-parity") if fixed else (REV,JOB,LABEL)
    d = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    root, = (d/"lease").glob("*/probe-"+rev)
    if (root/"git_commit.txt").read_text().strip() != rev:
        raise ValueError("revision")
    if not fixed and (root/"done.sha256").read_bytes() != (root.parent/"jobs"/root.name/"receipt.txt").read_bytes():
        raise ValueError("receipt")
    reports = {}
    for name in (".","sm/first","sm/resume","ppo/first","ppo/resume"):
        subprocess.run(["sha256sum","--quiet","-c","done.sha256"], cwd=root/name, check=True)
        if name != ".":
            report = reports[name] = json.loads((root/name/"probe.json").read_bytes())
            for field, file in [("onnx","policy.onnx"), ("checkpoint","latest.pt"),
                                ("reference","reference.pt")]:
                if field == "reference" and name.endswith("/first"):
                    continue
                if subprocess.check_output(["sha256sum",root/name/file]).split()[0].decode() != report[field]:
                    raise ValueError(field)
    log = (d/(label+".log")).read_bytes()
    parity, = [json.loads(line.removeprefix("S7 PARITY PASS ")) for line in log.decode().splitlines()
               if line.startswith("S7 PARITY PASS ")]
    if (d/(label+".rc")).read_bytes() != b"0\n" or (d/(label+".git_commit.txt")).read_text().strip()!=rev:
        raise ValueError("player run")
    result = dict(reports=reports, job=source(d,rev,job,1 if fixed else 0),
                  parity=parity, parity_log=sha(log), done=sha((root/"done.sha256").read_bytes()))
    if fixed:
        result["postcheck"] = postcheck(d,root)
    else:
        result["first_attempt"] = source(d,FAILED,"j305eeecc738347d2",1)
    return result


def validate(obj, fixed=False):
    rev, expected = (FIX,FIX_JOB) if fixed else (REV,JOB)
    plan = read_plan()
    reports = obj["reports"]
    job = obj["job"]
    if fixed:
        if job["rc"] != 1 or obj["postcheck"]["rc"] != 0:
            raise ValueError("wrapper failure or recovery misreported")
    elif job["rc"] != 0 or obj["first_attempt"]["rc"] != 1 or obj["first_attempt"]["revision"] != FAILED:
        raise ValueError("historical job")
    if ((job["id"],job["revision"]) != (expected,rev) or len(job["times"]) != 4
            or obj["parity"]["revision"] != rev
            or obj["parity"]["ref"] != json.loads((DEST/"train.json").read_bytes())[0]["name"]):
        raise ValueError("provenance")
    first = reports["sm/first"]
    if (len(first["task"]["reward"]) != 13 or len(first["task"]["termination"]) != 3
            or first["task"]["sampling"]!="return" or first["task"]["dt"]!=.02
            or not first["task"]["auto_reset"]):
        raise ValueError("task")
    for arm, n, span in (("sm",2048,128),("ppo",4096,24)):
        a,b = (reports[arm+"/"+phase] for phase in ("first","resume"))
        if a["checkpoint"] != b["parent"] or a["after"] != b["before"] or a["both"] < 1:
            raise ValueError("cold restore or overlap")
        if fixed:
            seam = b["boundary"]
            if (a["boundary"] is not None or "injected" in b or not 0 < seam["cut"] <= n
                    or seam["cursor"] != span%20 or seam["verified_before_step"] is not True):
                raise ValueError("sampler resume")
        for i,r in enumerate((a,b)):
            length = 48 if fixed and arm=="ppo" and i else span
            if (r["arm"] != arm or r["git_commit"] != rev or r["seed"] != 20261229
                    or r["lock"] != plan["locks"]["train.json"] or r["task"] != first["task"]
                    or r["motion"] != first["motion"] or r["before"] == r["after"]
                    or r["start"] != span*i or r["stop"] != span*i+length or r["envs"] != n
                    or r["sampled_frames"] < 2 or not 0 < r["peak_bytes"] <= r["reserved_bytes"]
                    or r["done"] != r["true_end"]+r["timeout"]
                    or r["terminated"] != r["true_end"]+r["both"]
                    or not math.isclose(r["transitions_s"]*r["seconds"],length*n)
                    or arm=="ppo" and r["adam"] != 20*(r["stop"]//24)):
                raise ValueError("rollout")
        for engine in ("mj","mx"):
            err = obj["parity"]["arms"][arm][engine]
            if (err["steps"] != 64 or not 0 <= err["action_max_abs"] <= 1e-4
                    or not 0 <= err["target_max_abs"] <= 1.1e-4):
                raise ValueError("parity")
    if first["injected"] != [[1,0,0],[0,1,1]]:
        raise ValueError("SM boundary")
    rewards, values, returns = reports["ppo/first"]["injected"]
    if abs(values[2]) < 1e-7 or any(not math.isclose(returns[i],
            rewards[i]+(.99*values[i] if i else 0.),abs_tol=1e-5) for i in range(3)):
        raise ValueError("PPO timeout")
    if sha(encode(obj)) != (FIX_RECEIPT if fixed else RECEIPT):
        raise ValueError("device receipt mismatch")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--collect", action="store_true")
    cli.add_argument("--fixed", action="store_true")
    args = cli.parse_args()
    archive = FIX_ARCHIVE if args.fixed else ARCHIVE
    obj = collect(args.fixed) if args.collect else json.loads(archive.read_bytes())
    validate(obj,args.fixed)
    status = "S7 cold resume evidence verified (GPU wrapper rc=1, postcheck rc=0)" if args.fixed else "S7 device receipt OK"
    print(encode(obj).decode().strip() if args.collect else status)
