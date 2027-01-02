"""S7 matched endpoints. Dry runs never load the simulator or dispatch a job."""
import argparse
import hashlib
import json
from pathlib import Path

PLAN = "996a8fec9b6f9cf0c07715e9fd57558fcd3904fbd1597e3f75e415be95d833c4"


def rollouts(start, stop):
    if not 0 <= start <= stop or start % 24 or stop % 24:
        raise ValueError("partial rollout")
    return range(start+24, stop+1, 24)


def budget(arm, seed):
    raw = (Path(__file__).parent/"s7locks/plan.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN:
        raise ValueError("unapproved plan")
    plan = json.loads(raw)
    if arm not in ("sm","ppo") or seed not in plan["seeds"]:
        raise ValueError("arm or seed")
    spec = plan["from_scratch"]
    n, stop = (spec[arm][k] for k in ("envs","steps"))
    if (n*stop != spec["total_per_job"] or n*stop != 100663296
            or (n,stop) != {"sm":(2048,49152),"ppo":(4096,24576)}[arm]
            or spec["ppo"]["rollout"] != 24 or spec["parent"] is not None):
        raise ValueError("budget")
    return dict(arm=arm, seed=seed, envs=n, steps=stop, transitions=n*stop,
                updates=len(rollouts(0,stop)) if arm=="ppo" else None,
                inject=False, plan=PLAN)


def execute(job, revision):
    import os
    import random
    import numpy as np
    import torch
    import train
    from s7_runtime import references, resume_boundary, ppo_run
    arm, seed = job["arm"], job["seed"]
    folder = Path.cwd()
    if (not __debug__ or job != budget(arm,seed) or not os.environ.get("CUDA_VISIBLE_DEVICES")
            or folder != train.ROOT/"s7/jobs"/f"{arm}-{seed}"
            or (folder/"git_commit.txt").read_text().strip() != revision
            or Path(__file__).resolve().parents[1] != train.ROOT/"s7/releases"/revision
            or Path("policy.onnx").exists() or Path("done.sha256").exists()):
        raise ValueError("dedicated S7 release and unfinished endpoint required")
    rows = references()
    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train.N, train.STEPS = job["envs"], job["steps"]
    train.INTERVAL = 1024 if arm=="sm" else 24*16
    state = train.journal("s7-"+arm, seed, revision)
    if not 0 <= state["step"] <= train.STEPS:
        raise ValueError("step")
    seam = resume_boundary(state, train.N)
    print("S7 BEGIN", json.dumps(dict(job=job, start=state["step"], boundary=seam)))
    r = train.environment(seed, folder, "sm")
    try:
        if (r._sampler is None or not r.env.unwrapped.cfg.auto_reset
                or r.motion.time_step_total != 2528373 or r.motion.num_clips != len(rows)
                or {p.name for p in r.motion.files} != {Path(t["file"]).name for t in rows}):
            raise ValueError("task mismatch")
        if arm == "sm":
            train.fit(r, "sm", state)
        else:
            ppo_run(r, state)
        proof = torch.load("latest.pt", map_location="cpu", mmap=True, weights_only=False)
        if proof["step"] != train.STEPS or proof["id"] != state["id"]:
            raise ValueError("incomplete endpoint")
        with open("done.sha256","x") as out:
            for file in ("git_commit.txt","latest.pt","policy.onnx","train.jsonl"):
                print(train.digest(Path(file)), file, sep="  ", file=out)
    finally:
        r.logger.close()
        r.env.unwrapped.close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("sm","ppo"))
    parser.add_argument("seed", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", metavar="RELEASE_SHA")
    args = parser.parse_args(argv)
    job = budget(args.arm, args.seed)
    if args.dry_run:
        print(json.dumps(job, sort_keys=True))
    else:
        import re
        if not re.fullmatch("[a-f0-9]{40}",args.run):
            raise ValueError("release")
        execute(job, args.run)


if __name__ == "__main__":
    main()
