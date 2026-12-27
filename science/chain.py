"""Mac-only one-shot bridge for gpu-sched, which has no after-success flag.

Run under a local supervisor. Only the stock scheduler selects cards.
No GPU is allocated for a missing prerequisite. A restart with an unresolved
registration requires manual verification, never speculative resubmission.
"""

import json
import os
import shlex
import subprocess as sp
import sys
from pathlib import Path

from enqueue import CLI, lab_config, register

ROOT = Path(__file__).resolve().parent


def submit_ready(seeds, rev):
    _, base, check = lab_config()
    cmd = (
        f"{check} && cd {shlex.quote(base)}/jobs && "
        'for n in 42 123 456; do if test -s "sm-$n/done.sha256"; then echo "$n"; fi; done'
    )
    try:
        ready = sp.check_output(
            ["ssh", "-A", "-oBatchMode=yes", "-oConnectTimeout=10", os.environ["LAB_HOST"], cmd],
            timeout=30,
            text=True,
        ).splitlines()
    except (sp.SubprocessError, OSError) as e:
        print("source inspection failed", str(e), flush=True)
        return
    for seed in sorted(seeds):
        if str(seed) not in ready:
            continue
        attempt = ROOT / f"mx-{seed}.intent"
        with attempt.open("x") as f:
            print(rev, file=f)
        seeds.remove(seed)
        try:
            receipt = register("mx", seed, rev, True)
        except Exception as e:  # noqa: BLE001 - preserve intent on ambiguous submission
            print("verify registration manually", seed, str(e), flush=True)
            continue
        with (ROOT / f"mx-{seed}.receipt").open("x") as f:
            json.dump(receipt, f)
        print(receipt, flush=True)


def main(rev):
    if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
        raise ValueError("bad revision")
    seeds = {42, 123, 456}
    plan = [
        {
            "seed": s,
            "wait_for": f"sm-{s}/done.sha256",
            "job": register("mx", s, rev)["job"]["name"],
        }
        for s in sorted(seeds)
    ]
    with (ROOT / "dependencies.json").open("x") as f:
        json.dump({"commit": rev, "after_success": plan}, f, indent=2)
    print(plan, flush=True)
    while True:
        with sp.Popen([CLI, "run"], stdout=sp.DEVNULL) as sched:
            while sched.poll() is None:
                try:
                    sched.wait(timeout=300 if seeds else None)
                except sp.TimeoutExpired:
                    submit_ready(seeds, rev)
            if sched.returncode:
                raise RuntimeError(
                    f"gpu-sched exited {sched.returncode}, inspect before restarting"
                )
        remaining = len(seeds)
        if remaining:
            submit_ready(seeds, rev)
        state = json.loads(sp.check_output([CLI, "status", "--json"]))
        if not state["pending_jobs"] and remaining == len(seeds):
            print("queue idle, unfulfilled sources", sorted(seeds), flush=True)
            break


if __name__ == "__main__":
    main(sys.argv[1])
