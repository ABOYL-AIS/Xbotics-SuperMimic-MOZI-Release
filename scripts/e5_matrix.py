"""Pin the E3 reference set. Check real, patched CPU exports before launching the GPU matrix."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from e2_matrix import OUT, REPO, UP, launch, read, sha, verify

ROOT = OUT.parent / "e5"
PLAN = json.loads((REPO / "configs/e5.json").read_text())


def prepare():
    assert not (ROOT / "refs").exists()
    for name in ("split.json", "quality.json"):
        shutil.copyfile(REPO / "eval/records/e3" / name, ROOT / name)
    split = json.loads((ROOT / "split.json").read_text())
    assert sha(ROOT / "split.json") == PLAN["split_sha256"]
    (ROOT / "refs").mkdir()
    for c in split["train"]["clips"]:
        name = c["clip"] + ".npz"
        shutil.copyfile(ROOT.parent / "e3/refs" / name, ROOT / "refs" / name)
        assert sha(ROOT / "refs" / name) == c["npz_sha256"]


def cpu():
    result = {}
    for arm in PLAN["arms"]:
        src = Path(tempfile.mkdtemp(prefix=f"cpu-{arm}-", dir=ROOT))
        shutil.copytree(UP / "rl", src / "rl")
        for name in ("tools", "bam", "model"):
            (src / name).symlink_to(UP / name)
        subprocess.run(["patch", "-s", "-d", src, "-p1", "-i",
                        REPO / "scripts/patches/cuda-reward-indices.patch"], check=True)
        subprocess.run([sys.executable, REPO / "scripts/e5_patch.py", src, arm], check=True)
        env = dict(os.environ, PYTHONPATH=f"{src}:{os.environ['PYTHONPATH']}")
        subprocess.run([sys.executable, "-Bu", REPO / "eval/e5_cpu.py", arm, ROOT, src],
                       cwd=src, env=env, check=True)
        result.update(json.loads((src / "result.json").read_text()))
    assert set(result) == {"P", "PG", "V1", "E2-C", "E4-YL"}
    with (ROOT / "cpu.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    mode = sys.argv[1]
    if mode == "prepare":
        prepare()
        sys.exit(0)
    for d in ("/", REPO, ROOT / "refs", ROOT / "split.json", os.environ["LAB_DATA_ROOT"]):
        assert read("findmnt", "-T", d, "-no", "OPTIONS").startswith("ro,")
    assert sha(ROOT / "split.json") == PLAN["split_sha256"]
    assert sha(ROOT / "diag.json") == sha(REPO / "eval/records/e5/diag.json")
    import e2_library as lib
    lib.OUT, lib.REFS = ROOT, ROOT / "refs"
    lib.main("check", "e3")
    if mode == "cpu":
        cpu()
    else:
        assert sha(ROOT / "cpu.json") == PLAN["cpu_sha256"]
        if mode == "train":
            launch(root=ROOT, split=PLAN["split_sha256"], plan=PLAN, patcher="e5_patch.py")
        elif mode == "evaluate":
            from e2_eval import evaluate
            keys = json.loads((ROOT / "matrix.json").read_text())["keys"]
            for key in keys:
                verify(key, ROOT)
            evaluate(ROOT, keys)
        else:
            raise ValueError(mode)
