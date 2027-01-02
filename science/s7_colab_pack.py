"""Offline CPU packer. Use the node4090 NFS archives, never a working-tree snapshot."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

from s7_colab import sha as file_sha

UNI = "6cab11f5f195e9a27cb5b3b1541cd4664c6394f4"
B2 = "d04683013f04e056c3d968ef7cdf4dee79ce40aa"
MOZI = "db66e771ed8fef0f0d43f0baf0d59b09a45539a8"
TRAIN = "0bc19c27560fc04f7b2819b6629b82152b94bf8492d21295e06ba1c7fe4b4ff6"
PACK = "e6800437a14fdc712e1f0d0c31d830785abb2eab8f7849d674b58d75429d2c7d"
UP = "repos/xbotics-supermimic-upstream/"
DATA = "xbotics-supermimic/sci-bench/s7/"
COMMON = ["s7locks/plan.json", "s7locks/train.json"]
FILES = {UNI: COMMON + ["s7_uni_train.py", "s7_uni_train.sh", "s7_uni.py", "s7_uni.json"],
         B2: COMMON + ["s7_mjlab.json", "s7_mjlab.py", "s7_plan.py", "s7_beyond.json",
                       "s7_beyond_probe.py", "s7locks/test.json", "s7_b2_train.py",
                       "s7_b2_gpu.py", "s7_b2_ledger.py", "s7_b2_audit.py", "s7_b2_env.py"]}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(repo, rev, name):
    return subprocess.check_output(["git", "-C", repo, "show", rev+":"+name])


def sources(repo, upstream, rev):
    files = {"science/"+n: blob(repo, rev, "science/"+n) for n in FILES[rev]}
    check(sha(files["science/s7locks/train.json"]) == TRAIN, "train")
    mozi = upstream/"mozi-stage1"
    names = ["LICENSE", "bam/hd1910M.json", "rl/core/hd1910m.py", "rl/tasks/supermimic/robot.py"]
    names += [p+"/__init__.py" for p in ("rl", "rl/core", "rl/tasks", "rl/tasks/supermimic")]
    names += ["rl/tasks/supermimic/configs/"+n+".py" for n in
              ("__init__", "actuator_cfg", "asset_cfg", "randomization_cfg", "reward_cfg", "train_cfg")]
    xml = "model/mjcf/robot_moziv1.1.xml"
    names.append(xml)
    for mesh in ET.fromstring(blob(mozi, MOZI, xml)).iter("mesh"):
        name = mesh.attrib["file"]
        check(Path(name).name == name, name)
        names.append("model/meshes/"+name)
    files.update({UP+"mozi-stage1/"+n: blob(mozi, MOZI, n) for n in names})
    if rev == UNI:
        u = upstream/"uni-s7"
        lock = json.loads(files["science/s7_uni.json"])
        names = {"README.md", "LICENSE", "pyproject.toml", "tasks/pyproject.toml"}
        for sub in ("src", "tasks/src", "LICENSES"):
            names.update(p.relative_to(u).as_posix() for p in (u/sub).rglob("*")
                         if p.suffix in {".py", ".typed", ".xml", ".yaml", ".txt"} and p.is_file())
        check(set(lock["git_blobs"]) <= names, "missing Uni files")
        for name in names:
            p = u/name
            check(p.resolve() == p, name)
            data = p.read_bytes()
            if name in lock["git_blobs"]:
                oid = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
                check(oid == lock["git_blobs"][name], name)
            files[UP+"uni-s7/"+name] = data
    for name, data in files.items():
        if not name.endswith(".STL"):
            check(not re.search(rb"-----BEGIN [^-]*PRIVATE KEY|gh[pousr]_[A-Za-z0-9]{30}|github_pat_|"
                                rb"https?://[^/\s]+:[^/\s]+@|(?<![\w}])/(?:home|Users)/", data), name)
    return files


def archive(dest, entries, method=zipfile.ZIP_DEFLATED):
    hashes = {}
    size = 0
    with zipfile.ZipFile(dest, "x") as z:
        for name, data in entries:
            check(name not in hashes, name)
            hashes[name] = sha(data)
            size += len(data)
            z.writestr(zipfile.ZipInfo(name), data, compress_type=method)
        z.writestr(zipfile.ZipInfo(dest.stem+".sha256"),
                   "".join(f"{v}  {k}\n" for k, v in hashes.items()))
    digest = file_sha(dest)
    print(dest.name, len(hashes), size, dest.stat().st_size, digest, flush=True)


def motions(base):
    raw = (base/"train.json").read_bytes()
    check(sha(raw) == TRAIN, "train manifest")
    rows = json.loads(raw)
    check(len(rows) == 579, "count")
    yield DATA+"refs-v1/train.json", raw
    for row in rows:
        p = base/row["file"]
        check(row["split"] == "train" and p.resolve() == base/"train"/p.name, "split")
        data = p.read_bytes()
        check(sha(data) == row["npz"], p.name)
        yield DATA+"refs-v1/"+row["file"], data


def main(out):
    root = Path(os.environ["LAB_REPO_ROOT"])
    base = Path(os.environ["LAB_OUT_ROOT"])/DATA
    check(out.resolve().parent == base and os.environ["CUDA_VISIBLE_DEVICES"] == "", "NFS CPU only")
    out.mkdir(mode=0o700)
    for rev, key in [(UNI, "uni"), (B2, "b2")]:
        src = sources(root/"Xbotics-SuperMimic-MOZI-Release", root/"xbotics-supermimic-upstream", rev)
        archive(out/(key+"-src.zip"), sorted(src.items()))
    path = base/"external/train.pt"
    check(path.resolve() == path, "compact path")
    data = path.read_bytes()
    check(sha(data) == PACK, "compact")
    archive(out/"uni-data.zip", [(DATA+"external/train.pt", data)])
    del data
    # NPZ members are already compressed. Keep their exact original byte streams.
    archive(out/"b2-data.zip", motions(base/"refs-v1"), zipfile.ZIP_STORED)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
