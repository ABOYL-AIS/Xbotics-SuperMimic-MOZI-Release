#!/usr/bin/env bash
# Build a read-only-by-convention, revision-pinned runtime, independent of live checkouts.
set -eo pipefail
source "${LAB_ENV_FILE:?set LAB_ENV_FILE to the remote environment script}"
set -u
cd "$(dirname "$0")/.."
rev=$(git rev-parse HEAD)
[[ -z $(git status --porcelain) ]]
S=${LAB_OUT_ROOT:?}/xbotics-supermimic/sci-bench
if [[ ${1:-} == --s3 ]]; then S=$S/s3; fi
if [[ ${1:-} == --s4 ]]; then S=$S/s4; fi
if [[ ${1:-} == --s5 ]]; then S=$S/s5; fi
if [[ ${1:-} == --s6 ]]; then S=$S/s6; fi
dest=$S/releases/$rev
up=${LAB_REPO_ROOT:?}/xbotics-supermimic-upstream/mozi-stage1
[[ $(git -C "$up" rev-parse HEAD) == db66e771ed8fef0f0d43f0baf0d59b09a45539a8 ]]
[[ -z $(git -C "$up" status --porcelain) ]]
export HOME=$S/home TMPDIR=$S/tmp PYTHONDONTWRITEBYTECODE=1
mkdir -p "$S/releases" "$HOME" "$TMPDIR"
mkdir "$dest"
git archive HEAD science scripts configs eval/e1_player.py eval/stage2_backend.py | tar xf - -C "$dest"
cp -r "$up/rl" "$dest/"
for i in model tools bam; do ln -s "$up/$i" "$dest/$i"; done
patch -s -d "$dest" -p1 -i "$dest/scripts/patches/cuda-reward-indices.patch"
"$LAB_ENV_ROOT/xbotics-supermimic/baseline/bin/python" "$dest/scripts/e7_patch.py" "$dest" PGA
if [[ ${1:-} == --s5 ]]; then "$LAB_ENV_ROOT/xbotics-supermimic/baseline/bin/python" "$dest/science/s5_patch.py" "$dest"; fi
cd "$dest"
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum SHA256SUMS
