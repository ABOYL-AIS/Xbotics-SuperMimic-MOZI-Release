"""Register one runnable job. Never reserve a GPU to wait for an upstream checkpoint."""

import argparse
import json
import os
import shlex
import subprocess as sp
from pathlib import Path, PurePosixPath

CLI = str(Path.home() / ".local/bin/gpu-sched")
S6 = ("slip-sm", "dual-sm")
S5 = ("curr-sm", "rev-sm")
S4 = ("ua-sm", "ua-ppo", "scale-sm", "scale-ppo", "native")


def remote_path(name):
    """Read a server path without resolving it against the Mac filesystem."""
    path = PurePosixPath(os.environ.get(name, ""))
    if not path.is_absolute() or path == path.parent or ".." in path.parts:
        raise ValueError(f"set {name} to an absolute remote path below /")
    return str(path)


def lab_config():
    env_file = remote_path("LAB_ENV_FILE")
    root = remote_path("LAB_OUT_ROOT")
    # The scheduler needs concrete paths before the remote shell starts.
    check = (
        f"source {shlex.quote(env_file)} && "
        f'test "${{LAB_OUT_ROOT%/}}" = {shlex.quote(root)}'
    )
    return env_file, f"{root}/xbotics-supermimic/sci-bench", check


def register(arm, seed, revision, submit=False):
    env_file, base, check = lab_config()
    parent = base
    s3 = arm in ("dr", "kl", "short")
    if s3:
        base += "/s3"
    if arm in S4:
        base += "/s4"
    if arm in S5:
        base += "/s5"
    if arm in S6:
        base += "/s6"
    key = f"{arm}-{seed}"
    name = f"ais242-{key}-{revision[:7]}"
    src = f"{base}/releases/{revision}"
    out = f"{base}/jobs/{key}"
    cwd = src
    tags = "lab:a100,lab:4090,lab:4080,smanager:a100,smanager:4080"
    if s3 or arm in S4 or arm in S5 + S6:
        tags = "lab:a100,lab:4090,lab:4080"
        var = "S3_LEASE_ROOT" if s3 else "S4_LEASE_ROOT"
        if arm in S5:
            var = "S5_LEASE_ROOT"
        if arm in S6:
            var = "S6_LEASE_ROOT"
        if var in os.environ:
            cwd = remote_path(var)
            if not cwd.startswith(base + "/lease/"):
                raise ValueError("expected isolated lease directory")
            out = f"{cwd}/jobs/{key}"
            check += f" && test {shlex.quote(cwd)}/jobs -ef {shlex.quote(base)}/jobs"
            tags = "smanager:a100,smanager:4080,lab:a100,lab:4090,lab:4080" if arm in S6 else "smanager:4080"
    if submit:
        state = json.loads(sp.check_output([CLI, "status", "--json"]))
        if any(
            f"ais242-{key}" in json.dumps(state[k])
            for k in ("pending_jobs", "active_lab_jobs", "leases")
        ):
            raise RuntimeError(f"already registered: {name}")
        check += f" && test -s {shlex.quote(src)}/SHA256SUMS"
        check += f" && test ! -e {shlex.quote(out)}/done.sha256"
        if arm in ("mx", "kl", "curr-sm"):
            check += f" && cd {shlex.quote(parent)}/jobs/sm-{seed}"
            check += " && sha256sum -c --quiet done.sha256"
        sp.run(
            [
                "ssh",
                "-A",
                "-oBatchMode=yes",
                "-oConnectTimeout=10",
                os.environ["LAB_HOST"],
                check,
            ],
            check=True,
        )
    cmd = shlex.join(
        [
            "env",
            f"LAB_ENV_FILE={env_file}",
            "bash",
            src + "/science/job.sh",
            arm,
            str(seed),
            revision,
        ]
    )
    checkpoint = shlex.join(["bash", src + "/science/save.sh", out])
    args = [
        CLI,
        "enqueue",
        "--name",
        name,
        "--issue",
        "AIS-242",
        "--project",
        "Xbotics-Challenge",
        "--priority",
        "70",
        "--size",
        "small",
        "--vram-gb",
        "14" if arm in ("sm", "dr", "short", "ua-sm", "scale-sm", *S5, *S6) else "10",
        "--gpu-count",
        "1",
        "--exclusive" if arm in S5 + S6 else "--co-share",
        "--tags",
        tags,
        "--cwd",
        cwd,
        "--git-commit",
        revision,
        "--out-dir",
        out,
        "--estimated-hours",
        "6" if arm in ("scale-ppo", "native", "rev-sm", "dual-sm") else "3",
        "--cmd",
        cmd,
        "--checkpoint-cmd",
        f'{checkpoint} "$GPUQ_CHECKPOINT"',
    ]
    if not submit:
        args.append("--dry-run")
    return json.loads(sp.check_output(args))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=["sm", "ppo", "mx", "dr", "kl", "short", *S4, *S5, *S6])
    cli.add_argument("seed", type=int, choices=[42, 123, 456])
    cli.add_argument("revision")
    cli.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    if len(args.revision) != 40 or any(
        c not in "0123456789abcdef" for c in args.revision
    ):
        cli.error("need full commit")
    print(json.dumps(register(**vars(args))))
