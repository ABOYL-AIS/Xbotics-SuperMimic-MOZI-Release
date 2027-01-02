"""Print compact verified S2 or S3 records on the NFS host. No remote writes."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def scheduler_result(run, job_id):
    candidates = [run / f"job_meta-{job_id}.json", *run.glob("gpuq-*/result.json")]
    matches = []
    for path in candidates:
        if path.is_file():
            result = json.loads(path.read_text())
            if result["job_id"] == job_id:
                matches.append((result, path.parent / "run.log"))
    if len(matches) != 1 or matches[0][0]["exit_code"] != 0:
        raise ValueError("expected one successful scheduler receipt for this job ID")
    return matches[0]


def collect(root, job, job_id):
    if not re.fullmatch(r"(ppo|sm|mx|kl|dr|short|curr-sm|rev-sm)-(42|123|456)", job) or not re.fullmatch(
        r"j[0-9a-f]+", job_id
    ):
        raise ValueError("invalid job or scheduler id")
    locks = root
    if job.split("-")[0] in ("dr", "kl", "short"):
        root = root / "s3"
    if job.startswith(("curr-sm-", "rev-sm-")):
        root = root / "s5"
    run = root / "jobs" / job
    ev = root / f"eval-{job}"
    log = ev.with_suffix(".log")
    lines = log.read_text().splitlines()
    check = "PASS 65 pairs 1497320 endpoints"
    durations = re.findall(r"^real\s+(\d+)m([\d.]+)s$", "\n".join(lines), re.MULTILINE)
    if (
        ev.with_suffix(".rc").read_text().strip() != "0"
        or lines.count(check) != 1
        or len(durations) != 2
    ):
        raise ValueError("expected completed benchmark and verification")
    files = ["latest.pt", "policy.onnx", "train.jsonl", "git_commit.txt"]
    done = {name: digest(run / name) for name in files}
    if (run / "done.sha256").read_text().splitlines() != [
        f"{h}  {name}" for name, h in done.items()
    ]:
        raise ValueError("training output changed")
    scheduler, run_log = scheduler_result(run, job_id)
    receipt = {
        "job": job,
        "train_commit": (run / "git_commit.txt").read_text().split()[0],
        "eval_commit": ev.with_suffix(".git_commit.txt").read_text().strip(),
        "locks": {split: digest(locks / f"{split}.json") for split in ("train", "test")},
        "scheduler": {
            k: scheduler[k] for k in ("job_id", "start_ts", "end_ts", "exit_code")
        },
        "job_wall_s": round(scheduler["end_ts"] - scheduler["start_ts"], 3),
        "done": done,
        "verify": check,
        "trials_crlf_sha256": digest(ev / "trials.csv"),
        "summary_sha256": digest(ev / "summary.json"),
        "run_log_sha256": digest(run_log),
        "eval_log_sha256": digest(log),
    }
    for key, (minutes, seconds) in zip(("benchmark_s", "verify_s"), durations):
        receipt[key] = round(60 * int(minutes) + float(seconds), 3)
    return {
        "receipt.json": json.dumps(receipt, sort_keys=True, indent=2) + "\n",
        **{n: (run / n).read_text() for n in files[2:]},
        **{n: (ev / n).read_text() for n in ("trials.csv", "summary.json")},
    }


if __name__ == "__main__":
    root = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/sci-bench"
    print(json.dumps(collect(root, *sys.argv[1:])))
