"""Export a path-free selected policy per run, its provenance, and every checkpoint digest."""
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

from e1_drive_bundle import check
from e2_matrix import verify, sha


def clean(name, data):
    check(name, data)
    if re.search(rb"/(?:home|Users)/|(?<!\d)(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.(?:\d{1,3}\.){1,2}\d{1,3}\b", data):
        raise ValueError(f"Local metadata in {name}")
    return data


def archive(root, key, dest):
    run = root / key
    verify(key, root)
    lock = root / "evaluation/locked.sha256"
    selection = root / "evaluation" / key / "selection.json"
    assert f"{sha(selection)}  {key}/selection.json" in lock.read_text().splitlines()
    pick = json.loads(selection.read_text())["selected"]
    checkpoints = run / "train/checkpoints"
    policy = checkpoints / f"iter{pick['step']}/policy.onnx"
    assert sha(policy) == pick["sha256"]
    files = {"selection.json": selection.read_bytes(), "locked.sha256": lock.read_bytes(),
             "policy.onnx": policy.read_bytes(), "git_commit.txt": (run / "git_commit.txt").read_bytes()}
    for name in ("manifest.json", "status.json"):
        files[name] = (run / "train" / name).read_bytes().replace(str(root).encode(), f"${root.name.upper()}_ROOT".encode())
    if root.name in ("e4", "e5", "e6", "e7"):
        files["training_final_status.json"] = files.pop("status.json")
    budget = json.loads(files["manifest.json"])["cli_args"]["iterations"]
    for step in range(1000, budget+1, 1000):
        name = f"iter{step}/sha256.txt"
        files[name] = (checkpoints / name).read_bytes()
    path = dest / f"{key}.tar"
    with tarfile.open(path, "x") as tar:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(clean(name, data)))
    with tarfile.open(path) as tar:
        assert set(tar.getnames()) == set(files)
        for name in files:
            assert tar.extractfile(name).read() == files[name]
    print(path.name, path.stat().st_size, sha(path))
    return path


def main(root):
    report, dest = root / "report", root / "cold"
    dest.mkdir()
    matrix = json.loads((report / "matrix.json").read_text())
    lines = dict(training=matrix["training"], evaluation=(root / "evaluation/revision").read_text().strip(),
                 export=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                 mozi_rl="db66e771ed8fef0f0d43f0baf0d59b09a45539a8",
                 MotrixLab="d72338a0da1c877b754a4688b49d59917bd8a731", gpu="NVIDIA GeForce RTX 4090")
    lines["locked.sha256"] = sha(root / "evaluation/locked.sha256")
    branch = {"e2": "feat/e2-motion-lib", "e3": "feat/e3-run-fix", "e4": "feat/e4-yaw-capacity",
              "e5": "feat/e5-propulsion", "e6": "feat/e6-elbows-ramp", "e7": "feat/e7-pg-arm"}[root.name]
    lines.update(branch=branch, phase=root.name, colab_runtime_allocated="false",
                 nfs_restore=f"$LAB_OUT_ROOT/xbotics-supermimic/{root.name}/",
                 drive=f"MOZI-Reproduction/{root.name}/outputs_4090/",
                 motion_library_sha256=json.loads((report / "split.json").read_text())["train"]["sha256"])
    for path in sorted(report.iterdir()):
        lines[path.name] = sha(path)
    for key in matrix["keys"]:
        path = archive(root, key, dest)
        lines[path.name] = sha(path)
    with (report / "git_commit.txt").open("x") as f:
        for k, v in lines.items():
            f.write(f"{k}={v}\n")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Assertions required")
    main(Path(sys.argv[1]))
