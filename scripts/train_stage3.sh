#!/usr/bin/env bash
# Invoked by run_stage1b after NFS, GPU, upstream and reference checks.
set -euo pipefail
repo=$1
run=$2
src=$3
parent=$4
export STAGE3_REFS=$5 STAGE3_ORIGIN=$6
py=$7
patch -s -d "$src" -p1 < "$repo/scripts/patches/stage3-finetune.patch"
export PYTHONPATH="$src:$repo/eval"
cd "$src"
train_phase() {
    local phase=$1 resume=$2 iterations=$3 interval=$4
    STAGE3_PHASE="$phase" "$py" -u -m rl.tasks.supermimic.train --recipe gencoord-moziv1 \
        --motion "$STAGE3_REFS" --no-cyclic --resume "$resume" --run-dir "$run/$phase" \
        --seed 42 --num-envs 512 --iterations "$iterations" --wm-batch-size 512 \
        --wm-num-batches 4 --policy-batch-size 512 --replay-ratio 12 --buffer-size 256 \
        --log-interval 32 --save-interval "$interval" --min-free-vram-gb 0 > "$run/$phase.log" 2>&1
}
if [[ -n ${8:-} ]]; then
    warm=$8
    (cd "$warm/checkpoints/iter0256" && sha256sum -c sha256.txt)
    jq -e '.max_abs < 1e-5 and .policy_sha256 == "38b3fe2a3b79d6835bead11407aa747df81925229a9db48e21559b5a885fa9ca"' "$warm/step0.json" >/dev/null
    "$py" "$repo/eval/verify_stage3_warm.py" "$warm"
    patch -s -d "$src" -p1 < "$repo/scripts/patches/stage3-root-velocity.patch"
    train_phase tune "$warm/checkpoints/iter0256" 256 256
    (cd "$run/tune/checkpoints/iter0256" && sha256sum -c sha256.txt)
    exit 0
fi
train_phase warm "$parent" 256 256
for snapshot in "$run"/warm/checkpoints/iter*/; do (cd "$snapshot" && sha256sum -c sha256.txt); done
"$py" "$repo/eval/verify_stage3_warm.py" "$run/warm"
train_phase tune "$run/warm/checkpoints/iter0256" 512 256
for snapshot in "$run"/tune/checkpoints/iter*/; do (cd "$snapshot" && sha256sum -c sha256.txt); done
"$py" "$repo/eval/verify_stage3_exports.py" "$STAGE3_ORIGIN" "$run"
