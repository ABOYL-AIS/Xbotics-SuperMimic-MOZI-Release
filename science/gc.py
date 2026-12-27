"""AIS-242 scoped cleanup. Read-only unless --apply is given."""

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "example.invalid/disabled"
MAIN = "db3a2083925979a7f0e9fc254f92d45df2c6c5cb"
PROTECTED = {"main", "exp/scientific-benchmark", "feat/e0-scale"}


def output(*cmd):
    return subprocess.check_output(cmd, cwd=HERE, text=True).strip()


def heads():
    listing = output("git", "ls-remote", "--heads", "origin")
    return {
        ref.removeprefix("refs/heads/"): sha
        for sha, ref in (line.split() for line in listing.splitlines())
    }


def branch_plan(refs, approved, opened):
    if refs.get("main") != MAIN:
        raise ValueError("unexpected remote main")
    green = {}
    for name, sha in sorted(refs.items()):
        if name in PROTECTED or name in opened:
            print("RED", name)
            continue
        if (
            name.startswith(("feat/", "agent/"))
            and approved.get(name) == sha
            and re.fullmatch("[0-9a-f]{40}", sha)
            and subprocess.run(
                ["git", "merge-base", "--is-ancestor", sha, MAIN], cwd=HERE
            ).returncode == 0
        ):
            print("GREEN", name, sha)
            green[name] = sha
        else:
            print("YELLOW", name)
    return green


def branches(apply):
    url = f"https://github.com/{REPO}"
    for flag in ([], ["--push"]):
        remote = output("git", "remote", "get-url", *flag, "--all", "origin")
        if remote not in {url, url + ".git"}:
            raise ValueError("unexpected remote")
    visibility = output("gh", "repo", "view", REPO, "--json", "visibility", "--jq", ".visibility")
    if visibility != "PRIVATE":
        raise ValueError("repository must remain private")
    prs = json.loads(
        output(
            "gh", "pr", "list", "-R", REPO, "--state", "open", "--limit", "1000",
            "--json", "headRefName,baseRefName",
        )
    )
    if len(prs) >= 1000:
        raise ValueError("incomplete open PR listing")
    opened = {name for pr in prs for name in pr.values()}
    refs = heads()
    approved = json.loads((HERE / "retired_branches.json").read_text())
    green = branch_plan(refs, approved, opened)
    if apply and green:
        if heads() != refs:
            raise ValueError("remote changed during review")
        # Delete all or none. Each ref must still be at its reviewed tip.
        leases = [f"--force-with-lease=refs/heads/{n}:{sha}" for n, sha in green.items()]
        output(
            "git", "push", "--atomic", "--no-follow-tags", *leases, "origin",
            *(f":refs/heads/{n}" for n in green),
        )
        if heads() != {n: s for n, s in refs.items() if n not in green}:
            raise RuntimeError("check remote refs after push")
    print("deleted" if apply else "would delete", len(green), "branches")


STAGES = ("e1", "e2", "e3", "e4", "e5", "e6")
RED = {"e7", "final-e7", "sci-bench", "datasets", "envs", "official_docs", "presentation"}
WEIGHTS = ("actor.pt", "critic.pt", "world_model.pt")


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("not a regular file")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def record_bytes(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing record")
    return path.read_bytes()


def read_record(path):
    return json.loads(record_bytes(path))


def safe_dir(path):
    return path.is_dir() and path.resolve() == path


def locked_selection(report, key, lock_name, expected):
    """Authenticate both the manifest and the exact bytes parsed for this run."""
    if not safe_dir(report / key):
        raise ValueError("missing or redirected selection")
    lock = record_bytes(report / lock_name)
    if hashlib.sha256(lock).hexdigest() != expected:
        raise ValueError("selection lock mismatch")
    raw = record_bytes(report / key / "selection.json")
    entry = f"{hashlib.sha256(raw).hexdigest()}  {key}/selection.json"
    if lock.decode().splitlines().count(entry) != 1:
        raise ValueError("selection not locked")
    return json.loads(raw)


def selections(stage, key):
    if stage.name == "e5":
        # All E5 runs were ranked twice. Never infer that a missing E6
        # directory means a run was not reselected.
        repo = HERE.parent
        original = read_record(repo / "eval/records/e5/timing.json")
        plan = read_record(repo / "configs/e6.json")
        yield locked_selection(
            stage / "evaluation", key, "locked.sha256", original["lock_sha256"]
        )
        yield locked_selection(
            stage.parent / "e6/reselect/evaluation", key,
            "reselect_locked.sha256", plan["reselect_sha256"],
        )
        return
    reports = stage.glob("eval-*") if stage.name == "e1" else [stage / "evaluation"]
    reports = [d for d in reports if safe_dir(d / key)]
    if len(reports) != 1:
        raise ValueError("ambiguous selection")
    yield read_record(reports[0] / key / "selection.json")


def candidates(stage, run):
    """Only completed legacy runs with an independently selected ONNX."""
    train = run / "train"
    checkpoints = train / "checkpoints"
    if not safe_dir(checkpoints):
        return
    status = read_record(train / "status.json")
    last = status["iteration"]
    if (
        status["status"] != "trained_candidate"
        or type(last) is not int
        or last <= 0
        or digest(train / "policy.onnx") != status["onnx_sha256"]
    ):
        raise ValueError("incomplete run")
    key = run.name.removeprefix("e1-")
    protected = {last}
    for rec in selections(stage, key):
        selected = rec["selected"]["step"]
        if rec["run"] != run.name or type(selected) is not int or not 0 < selected <= last:
            raise ValueError("wrong selection")
        best = checkpoints / f"iter{selected}"
        if not safe_dir(best) or digest(best / "policy.onnx") != rec["selected"]["sha256"]:
            raise ValueError("selected policy mismatch")
        protected.add(selected)
    for folder in sorted(checkpoints.iterdir()):
        match = re.fullmatch(r"iter([1-9][0-9]*)", folder.name)
        if not match or not safe_dir(folder):
            continue
        step = int(match[1])
        if step > last or step in protected:
            continue
        manifest = folder / "sha256.txt"
        if manifest.is_symlink() or not manifest.is_file():
            continue
        lines = manifest.read_text().splitlines()
        if f"{digest(folder / 'policy.onnx')}  policy.onnx" not in lines:
            raise ValueError("checkpoint policy mismatch")
        for name in WEIGHTS:
            path = folder / name
            if path.is_file() and not path.is_symlink():
                if f"{digest(path)}  {name}" not in lines:
                    raise ValueError("weight mismatch")
                yield path
    # Only duplicate staging files whose published exports are intact.
    for suffix in (".tmp", ".part"):
        tmp = train / ("policy.onnx" + suffix)
        if tmp.is_file() and not tmp.is_symlink() and digest(tmp) == status["onnx_sha256"]:
            yield tmp


def remove_checked(root, path, original):
    """Walk the fixed project subtree without following a replaced directory."""
    relative = path.relative_to(root)
    if ".." in relative.parts or relative.parts[0] not in STAGES:
        raise ValueError("protected stage")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        now = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
        if (
            not stat.S_ISREG(now.st_mode)
            or now.st_nlink != 1
            or not os.path.samestat(now, original)
            or (now.st_mtime_ns, now.st_size) != (original.st_mtime_ns, original.st_size)
        ):
            raise ValueError("file changed")
        os.unlink(path.name, dir_fd=fd)
    finally:
        os.close(fd)


def nfs(root, apply):
    if root.name != "xbotics-supermimic" or RED.intersection(root.parts) or not safe_dir(root):
        raise ValueError("expected an absolute, non-symlink project output directory")
    print("RED e7 final-e7 sci-bench and everything outside e1..e6")
    count = size = 0
    for name in STAGES:
        stage = root / name
        if not safe_dir(stage):
            continue
        for run in sorted(stage.iterdir()):
            if not re.fullmatch(r"(?:e1-)?[A-Z]+-(42|123)", run.name) or not safe_dir(run):
                continue
            try:
                plan = [(p, p.lstat()) for p in candidates(stage, run)]
            except (OSError, ValueError, TypeError, KeyError):
                print("YELLOW", name, run.name, "missing or invalid evidence")
                continue
            for path, info in plan:
                if info.st_nlink != 1 or not stat.S_ISREG(info.st_mode):
                    print("YELLOW", path.relative_to(root))
                    continue
                print("GREEN", path.relative_to(root), info.st_size, flush=True)
                if apply:
                    remove_checked(root, path, info)
                count += 1
                size += info.st_size
    print("deleted" if apply else "would delete", count, "files", size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("scope", choices=["nfs", "branches"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.scope == "branches":
        parser.error("Branch cleanup is disabled in the release")
    else:
        nfs(Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic", args.apply)
