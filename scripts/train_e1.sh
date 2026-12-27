#!/usr/bin/env bash
# Called only after verifying the five original motions and upstream revision.
set -euo pipefail
repo=$1 run=$2 src=$3 refs=$4 py=$5 arm=$6 seed=$7
[[ $arm =~ ^[ABCD]$ && $seed =~ ^(42|123)$ ]]
export PYTHONPATH="$src:$repo/eval" HOME="$run/home" XDG_RUNTIME_DIR="$run/runtime"
export TMPDIR="$run/tmp" TMP="$run/tmp" TEMP="$run/tmp"
mkdir -m 700 "$HOME" "$XDG_RUNTIME_DIR" "$TMPDIR"
patch -s -d "$src" -p1 < "$repo/scripts/patches/wp4-snapshots.patch"
"$py" "$repo/scripts/e1_patch.py" "$src" "$arm"
settings=(--cyclic --num-envs 2048 --iterations 8000 --wm-batch-size 2048 --wm-num-batches 10
          --policy-batch-size 2048 --replay-ratio 24 --buffer-size 500 --save-interval 1000)
{
    echo "arm=$arm seed=$seed init=scratch"
    echo "${settings[*]}"
    (cd "$repo" && sha256sum scripts/patches/wp4-snapshots.patch scripts/e1_{forward,patch}.py)
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name --format=csv,noheader
} >> "$run/git_commit.txt"
check=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
[[ -z $check ]]
[[ $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits) -ge 21000 ]]
cd "$src"
"$py" -u -m rl.tasks.supermimic.train --recipe gencoord-moziv1 --motion "$refs" --run-dir "$run/train" \
    --seed "$seed" --log-interval 100 --min-free-vram-gb 0 "${settings[@]}" > "$run/train.log" 2>&1
for step in {1000..8000..1000}; do
    (cd "$run/train/checkpoints/iter$step" && sha256sum -c sha256.txt)
done
