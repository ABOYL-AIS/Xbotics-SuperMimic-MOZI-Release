"""Validate the pinned E1 tar locally. Only --gpu allocates a paid VM."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time
import uuid

CLI = Path.home() / ".local/bin/colab"
JOB = Path(__file__).with_name("e1_cloud.sh").resolve()
BUNDLE = "09de2c4d7ebb45693c12bd517964ad964b10f0c94ee1b62d173b8e023ae90a2f"
LIMIT = {"G4": 9000, "A100": 9000, "L4": 21600, "H100": 6600}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def colab(*args, timeout=60, strict=True):
    env = dict(os.environ, COLAB_CLI_REQUEST_TIMEOUT="80", COLAB_CLI_ASSIGN_RETRIES="0")
    proc = subprocess.run([CLI, *args], timeout=timeout, stdin=subprocess.DEVNULL, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout[-1500:], flush=True)
    if strict:
        proc.check_returncode()
    return proc.stdout


def idle(*, before):
    if before:
        usage = colab("usage")
        sessions = colab("sessions")
    else:
        try:
            sessions = colab("sessions")
        finally:
            usage = colab("usage")
    require("No active sessions" in sessions and "Usage rate: 0.00/hr" in usage
            and "Active assignments: 0" in usage, "Check sessions and usage manually")
    return float(re.search(r"Current balance: ([\d.]+)", usage)[1])


def train(args):
    tag = "e1-" + uuid.uuid4().hex[:12]
    work = args.output.resolve() / tag
    work.mkdir(mode=0o700)
    ssh = ["ssh", "-A", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", args.host]
    nfs = f"""set -eo pipefail
source {shlex.quote(args.lab_env)}
cd "$LAB_OUT_ROOT/xbotics-supermimic"
export TMPDIR="$LAB_ENV_ROOT/xbotics-supermimic/tmp"
[[ $(findmnt -T . -no FSTYPE) == nfs* && $(findmnt -T "$TMPDIR" -no FSTYPE) == nfs* ]]
"""
    subprocess.run([*ssh, nfs + 'df -h / "$PWD"'], timeout=30, check=True)
    start = idle(before=True)
    deadline = time.monotonic() + LIMIT[args.gpu]

    def remaining(seconds):
        budget = min(seconds, int(deadline - time.monotonic()))
        require(budget > 10, "VM wall time exceeded")
        return budget

    def step(options, seconds):
        duration = remaining(seconds)
        command = f"cd /content && timeout -k 10 {duration}s bash e1_cloud.sh {options}"
        code = work / "step.py"
        code.write_text(f'import subprocess\nsubprocess.run(["bash","-c",{command!r}], check=True)\n'
                        'print("E1_OK")\n')
        reply = colab("exec", "-s", tag, "-f", code, "--timeout", str(duration+20),
                      timeout=remaining(duration+30))
        require("E1_OK" in reply, "Remote step failed")
        return reply

    def retrieve(key, reply):
        filename = key + ".tgz"
        match = re.search(r"([a-f0-9]{64})  " + re.escape(filename), reply)
        require(match, "Missing return digest")
        path = work / filename
        colab("download", "-s", tag, "/content/" + filename, path, timeout=remaining(240))
        require(digest(path) == match[1], "Download digest mismatch")
        target = tag + "-" + key.removeprefix("e1-colab59487e0-")
        restore = nfs + f"""mkdir -p e1
cd e1
mkdir {target}
cd {target}
tar --no-same-owner --no-same-permissions -xzf -
for dir in train/checkpoints/iter????; do
    (cd "$dir" && sha256sum -c --quiet sha256.txt)
done
cat time.txt
"""
        with path.open("rb") as payload:
            subprocess.run([*ssh, restore], stdin=payload, timeout=remaining(210), check=True)

    def terminate(*_):
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, terminate)
    print("Run tag", tag, args.gpu, flush=True)
    try:
        colab("new", "-s", tag, "--gpu", args.gpu, timeout=120)
        colab("usage")
        colab("upload", "-s", tag, args.bundle, "/content/train.tar.gz", timeout=180)
        colab("upload", "-s", tag, JOB, "/content/e1_cloud.sh", timeout=90)
        step(f"setup {args.gpu}", 600)
        retrieve("smoke", step("smoke", 540))
        for seed in (42, 123):
            for arms in ("ABCD" if args.gpu == "L4" else ("AB", "CD")):
                reply = step(f"{seed} " + " ".join(arms), 3500)
                for arm in arms:
                    retrieve(f"e1-colab59487e0-{arm}-{seed}", reply)
    finally:
        try:
            colab("stop", "-s", tag, strict=False)
        finally:
            print(f"Net CU {start-idle(before=False):.2f}")
    print("Frozen CPU evaluation after receipt: bash scripts/run_e1.sh evaluate", "e1/" + tag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--gpu", choices=LIMIT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--host")
    parser.add_argument("--lab-env")
    args = parser.parse_args()
    require(digest(args.bundle) == BUNDLE, "Unrecognized training bundle")
    print("Bundle SHA-256 OK", BUNDLE)
    if args.gpu:
        require(args.host and not args.host.startswith("-") and args.lab_env and args.output,
                "Specify --host, --lab-env and --output")
        train(args)
