"""Use one frozen candidate matrix. Reuse the same training and GPU guards as E2."""
import json
import os
import shutil
import subprocess
import sys

from e2_matrix import OUT, REPO, UP, launch, read, sha, verify

ROOT = OUT.parent / "e3"
PLAN = json.loads((REPO / "configs/e3.json").read_text())


def ledger():
    src = ROOT / "cpu"
    shutil.copytree(UP / "rl", src / "rl")
    for name in ("tools", "bam", "model"):
        (src / name).symlink_to(UP / name)
    subprocess.run(["patch", "-s", "-d", src, "-p1", "-i",
                    REPO / "scripts/patches/cuda-reward-indices.patch"], check=True)
    subprocess.run([sys.executable, REPO / "scripts/e3_patch.py", src, "H"], check=True)
    env = dict(os.environ, PYTHONPATH=f"{src}:{os.environ['PYTHONPATH']}")
    subprocess.run([sys.executable, "-Bu", REPO / "eval/e3_ledger.py", ROOT], cwd=src, env=env, check=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    for d in ("/", REPO, ROOT / "refs", ROOT / "split.json", os.environ["LAB_DATA_ROOT"]):
        assert read("findmnt", "-T", d, "-no", "OPTIONS").startswith("ro,")
    assert PLAN["steps"] == list(range(1000, 10001, 1000)) and PLAN["seeds"] == [42, 123]
    assert PLAN["arms"] == ["C", "H"]
    mode = sys.argv[1]
    if mode == "ledger":
        ledger()
    else:
        frozen = json.loads((REPO / "configs/e3-lock.json").read_text())
        for name, digest in frozen.items():
            assert sha(ROOT / name) == digest, name
        if mode == "train":
            launch(root=ROOT, split=frozen["split.json"], plan=PLAN, patcher="e3_patch.py")
        elif mode == "evaluate":
            from e2_eval import evaluate
            keys = json.loads((ROOT / "matrix.json").read_text())["keys"]
            for key in keys:
                verify(key, ROOT)
            evaluate(ROOT, keys)
        else:
            raise ValueError(mode)
