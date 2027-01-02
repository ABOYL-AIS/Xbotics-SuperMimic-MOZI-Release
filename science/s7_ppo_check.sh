#!/usr/bin/env bash
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -u
cd "$(dirname "$0")/.."
D="$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7"
[[ $(findmnt -T "$D" -no FSTYPE) == nfs* ]]
[[ $(git -C "$LAB_REPO_ROOT/xbotics-supermimic-upstream/mozi-stage1" rev-parse HEAD) == db66e771ed8fef0f0d43f0baf0d59b09a45539a8 ]]
export HOME="$D/home" TMPDIR="$D/tmp" TEMP="$D/tmp" TMP="$D/tmp"
export PYTHONPATH="$PWD/eval:$PWD/scripts:$PWD/science:$LAB_REPO_ROOT/xbotics-supermimic-upstream/mozi-stage1" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 MUJOCO_GL=egl XDG_CACHE_HOME="$D/home/.cache" MPLCONFIGDIR="$D/home/matplotlib" WARP_CACHE_PATH="$D/tmp/warp"
ulimit -c 0
run_ppo() { bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --bind "$D/tmp" /tmp --bind "$D/home" "$D/home" --bind "$D/tmp" "$D/tmp" -- "$LAB_ENV_ROOT/xbotics-supermimic/baseline/bin/python" -Bu "$@"; }
run_ppo - <<'PY'
import os, shutil, subprocess, sys, tempfile
from pathlib import Path

src = Path(os.environ["LAB_REPO_ROOT"])/"xbotics-supermimic-upstream/mozi-stage1"
with tempfile.TemporaryDirectory() as tmp:
    # Same private upstream copy and two patches used by science/stage.sh.
    if subprocess.check_output(["git", "--no-optional-locks", "-C", src, "status",
                                "--porcelain", "--", "rl", "tools", "bam", "model"]):
        raise RuntimeError("upstream worktree changed")
    shutil.copytree(src/"rl", Path(tmp)/"rl", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("tools", "bam", "model"):
        (Path(tmp)/name).symlink_to(src/name)
    subprocess.run(["patch", "-s", "-d", tmp, "-p1", "-i",
                    Path.cwd()/"scripts/patches/cuda-reward-indices.patch"], check=True)
    subprocess.run([sys.executable, "scripts/e7_patch.py", tmp, "PGA"], check=True)
    os.environ["PYTHONPATH"] = tmp+":"+os.environ["PYTHONPATH"]
    subprocess.run([sys.executable, "-Bu", "science/s7_ppo_check.py"], check=True)
PY
