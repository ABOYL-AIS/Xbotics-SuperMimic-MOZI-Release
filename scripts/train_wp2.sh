#!/usr/bin/env bash
# run_stage1b has already checked NFS, upstream, initial weights, GPU and base references.
set -euo pipefail
repo=$1
run=$2
src=$3
parent=$4
base=$5
py=$6
export PYTHONPATH="$src:$repo/eval"
archive="$LAB_DATA_ROOT/xbotics-supermimic/lafan1/reference.zip"
patch -s -d "$src" -p1 < "$repo/scripts/patches/wp2.patch"
(cd "$repo" && sha256sum scripts/patches/wp2.patch configs/wp2-extra.json) >> "$run/git_commit.txt"
iterations=3072
interval=512
if [[ $# == 8 ]]; then
    previous=$7
    step=$(printf 'iter%04d' "$8")
    parent="$previous/train/checkpoints/$step"
    (cd "$parent" && sha256sum -c sha256.txt)
    cp -R "$previous/refs" "$run/refs"
    cp "$previous/quality.json" "$previous/split.json" "$run/"
    (cd "$run/refs" && jq -r '.[] | "\(.sha256)  \(.clip).npz"' ../quality.json | sha256sum -c -)
    patch -s -d "$src" -p1 < "$repo/scripts/patches/wp2-tune.patch"
    echo "resume=$(basename "$previous")/$step" >> "$run/git_commit.txt"
    (cd "$repo" && sha256sum scripts/patches/wp2-tune.patch) >> "$run/git_commit.txt"
    iterations=768
    interval=128
else
    "$py" "$repo/scripts/retarget_stage1.py" "$repo/configs/wp2-extra.json" "$archive" "$run/refs" > "$run/retarget.log"
    "$py" "$repo/eval/wp2_library.py" "$repo" "$archive" "$base" "$run"
fi
"$py" -u -m rl.tasks.supermimic.train --recipe gencoord-moziv1 --motion "$run/refs" --no-cyclic \
    --resume "$parent" --run-dir "$run/train" --seed 42 --num-envs 512 --iterations "$iterations" \
    --wm-batch-size 512 --wm-num-batches 4 --policy-batch-size 512 --replay-ratio 12 \
    --buffer-size 256 --log-interval 64 --save-interval "$interval" --min-free-vram-gb 0 > "$run/train.log" 2>&1
for ((i=interval; i<=iterations; i+=interval)); do
    step=$(printf '%04d' "$i")
    (cd "$run/train/checkpoints/iter$step" && sha256sum -c sha256.txt)
done
# Rank only the five original clips in MuJoCo: survival, successes, then mean root RMSE.
