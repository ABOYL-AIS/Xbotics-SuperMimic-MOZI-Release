#!/usr/bin/env bash
# Default: train two rounds, select on Stage-1 only, then compare. --replay uses saved snapshots.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse HEAD)
pkg=xbotics-supermimic
ven="$LAB_ENV_ROOT/$pkg"
deps="$LAB_REPO_ROOT/$pkg-upstream"
data="$LAB_DATA_ROOT/$pkg"
runs="$LAB_OUT_ROOT/$pkg"
tag=wp2-${rev:0:7}-$(date -u +%Y%m%dT%H%M%SZ)
mozi="$deps/mozi-stage1"
motrix="$deps/MotrixLab-stage0"
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
df -h / "$runs"
for dir in "$repo" "$ven" "$deps" "$data" "$runs"; do [[ $(findmnt -T "$dir" -no FSTYPE) == nfs* ]]; done
for dir in "$repo" "$mozi" "$motrix"; do [[ -z $(git -C "$dir" status --porcelain) ]]; done
[[ $(git -C "$mozi" rev-parse HEAD) == db66e771ed8fef0f0d43f0baf0d59b09a45539a8 ]]
[[ $(git -C "$motrix" rev-parse HEAD) == d72338a0da1c877b754a4688b49d59917bd8a731 ]]
if [[ $# == 0 ]]; then
    bash "$repo/scripts/run_stage1b.sh" "$tag-train" --wp2
    train="$runs/$tag-train"
    tune="$runs/$tag-tune"
elif [[ $# == 1 && $1 == --replay ]]; then
    train="$runs/wp2-0d26bd8"
    tune="$runs/wp2-cb6f88d"
else
    echo 'Usage: bash scripts/run_wp2.sh [--replay]' >&2
    exit 2
fi
export UV_CACHE_DIR="$ven/cache/uv" PIP_CACHE_DIR="$ven/cache/pip" TORCH_HOME="$ven/cache/torch" HF_HOME="$ven/cache/hf" TMPDIR="$ven/tmp"
export XDG_CACHE_HOME="$ven/cache" XDG_CONFIG_HOME="$ven/config" XDG_DATA_HOME="$ven/data" XDG_STATE_HOME="$ven/state"
export MPLCONFIGDIR="$ven/cache/mpl" MPLBACKEND=Agg CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$repo/eval:$mozi:$motrix/motrix_env_core/src:$motrix/motrix_env_motrixsim/src"
export MTX_SITE="$ven/stage0/lib/python3.12/site-packages"
py="$ven/baseline/bin/python"
base="$data/stage1-fdc2717"
held="$runs/stage4-1ae55bd/refs"
v1="$runs/stage1b-f0c1250/train/checkpoints/policy_iter2048.onnx"
out="$runs/$tag"
mkdir "$out"
cd "$out"
echo "Results: $tag"
wait_all() {
    local failed=0 pid
    for pid in "$@"; do wait "$pid" || failed=1; done
    return "$failed"
}
rank_phase() {
    local phase=$1 folder=$2 interval=$3 step snapshot
    local -a jobs=()
    mkdir "$out/$phase"
    for ((step=interval; step<=6*interval; step+=interval)); do
        snapshot=$(printf 'iter%04d' "$step")
        "$py" "$repo/eval/stage1_tracking.py" "$repo/configs/stage1.json" \
            "$folder/train/checkpoints/$snapshot/policy.onnx" "$base" \
            "$out/$phase/selection/$step" > "$phase/select-$step.log" &
        jobs+=("$!")
    done
    wait_all "${jobs[@]}"
    "$py" "$repo/eval/wp2_select.py" "$repo" "$data/lafan1/reference.zip" "$folder" "$out/$phase"
}
rank_phase train "$train" 512
origin=$(jq -r .selected train/selection.json)
if [[ $# == 0 ]]; then
    bash "$repo/scripts/run_stage1b.sh" "$tag-tune" --wp2-tune "$tag-train" "$origin"
fi
grep -Fx "resume=$(basename "$train")/$(printf 'iter%04d' "$origin")" "$tune/git_commit.txt"
cmp "$train/split.json" "$tune/split.json"
rank_phase tune "$tune" 128
"$py" "$repo/eval/wp2_select.py" "$out"
run="$train"
if [[ $(jq -r .phase selection.json) == tune ]]; then run="$tune"; fi
chosen=$(printf 'iter%04d' "$(jq -r .step selection.json)")
v2="$run/train/checkpoints/$chosen/policy.onnx"
echo "Selected $(basename "$run")/$chosen on base only"
{
    echo "evaluation=$rev"
    echo "MotrixLab=$(git -C "$motrix" rev-parse HEAD)"
    for phase in "$train" "$tune"; do
        echo "training_run=$(basename "$phase")"
        cat "$phase/git_commit.txt"
    done
    echo "selected=$(basename "$run")/$chosen"
} > git_commit.txt
"$py" "$repo/eval/stage4_split.py" "$repo" "$data/lafan1/reference.zip" "$base" "$held" "$v1" "$out/v1-split.json"
run_pair() {
    local version=$1 suite=$2 model=$3 config=$4 refs=$5
    local trial="$out/$version/$suite"
    mkdir -p "$trial"
    "$py" "$repo/eval/stage1_tracking.py" "$repo/configs/$config.json" "$model" "$refs" "$trial/mj_oracle" > "$trial/oracle.log"
    "$py" -c 'import os, sys, runpy; sys.path.append(os.environ["MTX_SITE"]); runpy.run_module("wp2_pair",run_name="__main__")' \
        "$repo" "$run" "$out" "$model" "$refs" "$(mktemp -d "$TMPDIR/wp2-scene.XXXXXX")" "$version" "$suite"
}
pids=()
for version in v1 v2; do
    model=$v1
    if [[ $version == v2 ]]; then model=$v2; fi
    run_pair "$version" base "$model" stage1 "$base" &
    pids+=("$!")
    run_pair "$version" held "$model" stage4 "$held" &
    pids+=("$!")
done
wait_all "${pids[@]}"
"$py" "$repo/eval/wp2_audit.py" "$run/refs" "$held" "$out"
"$py" "$repo/eval/wp2_compare.py" "$out"
if [[ -n ${MUJOCO_EGL_DEVICE_ID:-} ]]; then
    unset CUDA_VISIBLE_DEVICES
    export __GL_SHADER_DISK_CACHE_PATH="$ven/cache/egl"
    "$py" "$repo/eval/render_stage4.py" "$out/v2/held"
fi
