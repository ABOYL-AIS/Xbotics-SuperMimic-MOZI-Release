"""Read-only, post hoc numerical diagnostics. Never score or filter trials."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

from s7_tables import BASE, SEEDS, encode, sha


def inspect(root, seed, arm="ppo", engine="mj"):
    d = root/f"eval-control_{arm}-{seed}"
    archived = BASE/f"control/{arm}/{arm}-{seed}"
    receipt = json.loads((archived/"receipt.json").read_bytes())
    log = d.with_suffix(".log").read_bytes()
    raw = (d/"trials.csv").read_bytes()
    if (sha(log)!=receipt["log_sha256"] or sha(raw)!=receipt["sha256"]["trials.csv"]
            or raw.replace(b"\r\n", b"\n")!=(archived/"trials.csv").read_bytes()):
        raise ValueError("changed source")
    jumps = []
    prefix_max = 0.
    count = 0
    for r in csv.DictReader(io.StringIO(raw.decode())):
        if r["engine"]!=engine:
            continue
        count += 1
        path = d/f"{seed}-{r['clip']}-{r['case']}-{engine}.npz"
        with path.open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest()!=r["trace"]:
                raise ValueError("trace changed")
            fp.seek(0)
            with np.load(fp,allow_pickle=False) as z:
                q = z["qpos"]
        if q.shape!=(int(r["n_steps"]),26) or not np.isfinite(q).all():
            raise ValueError("invalid state sequence")
        first = int(r["first"]) if r["first"] else None
        # Endpoints are 1-based. The first difference ends at endpoint 2.
        displacement = np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1)
        prefix = displacement[:(first or len(q))-1]
        prefix_max = max(prefix_max,float(prefix.max(initial=0)))
        ids = np.flatnonzero(displacement>1.)+2
        if len(ids):
            jumps.append(dict(clip=r["clip"],case=r["case"],first_failure=first,
                              endpoints=ids.tolist(),max_m=round(float(displacement.max()),6)))
    if count!=655:
        raise ValueError("incomplete diagnostics")
    result = dict(seed=seed, max_m_through_first_failure_or_end=round(prefix_max,6),
                  jumps_over_one_m=jumps)
    result[engine+"_trials"] = count
    if engine == "mj":
        result["qacc_warnings"] = log.count(b"WARNING: Nan, Inf or huge value in QACC")
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=("ppo", "sm"), nargs="?", default="ppo")
    cli.add_argument("engine", choices=("mj", "mx"), nargs="?", default="mj")
    args = cli.parse_args()
    root = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    print(encode([inspect(root,s,args.arm,args.engine) for s in SEEDS]).decode(),end="")
