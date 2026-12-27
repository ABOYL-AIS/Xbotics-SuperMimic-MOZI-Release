"""Rebuild the private Drive input from the verified scripts/e1_bundle.sh archive."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import zipfile

from e1_colab import BUNDLE, require

REV = "febc8b79546d5dfeeecb2a19ecabc6bd765ce5cb"
ROOT = Path(__file__).resolve().parents[1]
SENSITIVE = re.compile(
    rb"-----BEGIN [^-]*PRIVATE KEY-----|github_pat_[a-zA-Z0-9_]{20,}|gh[pousr]_[a-zA-Z0-9]{25,}|"
    rb"AIza[\w-]{35}|ya29\.|AKIA[A-Z0-9]{16}|sk-[\w-]{25,}|https?://[^/\s]+:[^/\s]+@|"
    rb"(?i:bearer\s+[\w.-]{16,}|(?:password|access_token|refresh_token|api_key|client_secret)"
    rb"[\x22']?\s*[:=]\s*[\x22'][^\x22'\s]{5,})"
)


def check(name, data):
    require(not SENSITIVE.search(data), f"Review possible credential in {name}")


def git_file(name):
    return subprocess.check_output(["git", "show", f"{REV}:{name}"], cwd=ROOT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(source, target):
    raw = source.read_bytes()
    require(sha(raw) == BUNDLE, "Need the pinned training-only archive")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        files = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    for name in files.keys():
        if name.startswith(("scripts/", "configs/", "eval/")):
            require(files[name] == git_file(name), name)
    files["scripts/train_e1.sh"] = git_file("scripts/train_e1.sh")
    files["revisions.txt"] = (f"project={REV}\nbranch=feat/e1-factorial\n".encode()
                              + files["revisions.txt"].split(b"\n", 1)[1])
    clips = json.loads(git_file("eval/records/stage1-fdc2717/quality.json"))
    expected = {f"refs/{c['clip']}.npz": c["sha256"] for c in clips}
    actual = {k: sha(v) for k, v in files.items() if k.endswith(".npz")}
    require(len(expected) == 5 and actual == expected, "Training set changed")
    for name in expected:
        with zipfile.ZipFile(io.BytesIO(files[name])) as z:
            for entry in z.namelist():
                require(entry.endswith(".npy") and "/" not in entry, entry)
                check(entry, z.read(entry))
    files.pop("files.sha256")
    files["files.sha256"] = "".join(
        f"{sha(files[k])}  ./{k}\n" for k in sorted(files)
    ).encode()
    for name, data in files.items():
        check(name, data)
    with target.open("xb") as out, gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as archive:
            for name, data in sorted(files.items()):
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
    print(len(files), "files, 5 frozen clips,", sha(target.read_bytes()), target.name)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
