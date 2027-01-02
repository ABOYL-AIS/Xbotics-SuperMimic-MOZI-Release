#!/usr/bin/env bash
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -u
cd "$(dirname "$0")/.."
rev=$(git rev-parse HEAD)
[[ -z $(git status --porcelain) ]]
d=$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7
[[ $(stat -f -c %T "$d") == nfs* ]]
export HOME=$d/home TMPDIR=$d/tmp PYTHONDONTWRITEBYTECODE=1
up=$LAB_REPO_ROOT/xbotics-supermimic-upstream/mozi-stage1
[[ $(git -C "$up" rev-parse HEAD) == db66e771ed8fef0f0d43f0baf0d59b09a45539a8 ]]
[[ -z $(git -C "$up" status --porcelain) ]]
mkdir -p "$d/releases"
src=$d/releases/$rev
mkdir "$src"
git archive HEAD science/{s7_runtime.py,s7_train.py,s7_probe.py,s7_probe.sh,s7_ppo.py,s7_lock.py,s7_plan.py,train.py,s7locks/train.json,s7locks/plan.json} scripts configs | tar xf - -C "$src"
cp -r "$up/rl" "$src/"
for i in model tools bam; do ln -s "$up/$i" "$src/$i"; done
patch -s -d "$src" -p1 -i "$src/scripts/patches/cuda-reward-indices.patch"
"$LAB_ENV_ROOT/xbotics-supermimic/baseline/bin/python" "$src/scripts/e7_patch.py" "$src" PGA
cd "$src"
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum SHA256SUMS
