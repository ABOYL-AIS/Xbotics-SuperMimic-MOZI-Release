#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse HEAD)
pkg=xbotics-supermimic
ven="$LAB_ENV_ROOT/$pkg"
deps="$LAB_REPO_ROOT/$pkg-upstream"
data="$LAB_DATA_ROOT/$pkg"
runs="$LAB_OUT_ROOT/$pkg"
mozi="$deps/mozi-stage1"
motrix="$deps/MotrixLab-stage0"
nvidia-smi && df -h / .
for dir in "$repo" "$ven" "$deps" "$data" "$runs"; do [[ $(findmnt -T "$dir" -no FSTYPE) == nfs* ]]; done
for dir in "$repo" "$mozi" "$motrix"; do [[ -z $(git -C "$dir" status --porcelain) ]]; done
[[ $(git -C "$mozi" rev-parse HEAD) == db66e771ed8fef0f0d43f0baf0d59b09a45539a8 ]]
[[ $(git -C "$motrix" rev-parse HEAD) == d72338a0da1c877b754a4688b49d59917bd8a731 ]]
export TORCH_HOME="$ven/cache/torch" HF_HOME="$ven/cache/hf" TMPDIR="$ven/tmp"
export XDG_CACHE_HOME="$ven/cache" XDG_CONFIG_HOME="$ven/config" XDG_DATA_HOME="$ven/data" XDG_STATE_HOME="$ven/state"
export MPLCONFIGDIR="$ven/cache/mpl" MPLBACKEND=Agg CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl TORCH_COMPILE_DISABLE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$repo/eval:$mozi:$motrix/motrix_env_core/src:$motrix/motrix_env_motrixsim/src"
export MTX_SITE="$ven/stage0/lib/python3.12/site-packages"
py="$ven/baseline/bin/python"
base="$data/stage1-fdc2717"
held="$runs/stage4-1ae55bd/refs"
out=$(mktemp -d "$runs/wp4-${rev:0:7}-XXXXXX")
cd "$out"
echo "Results: $out"
{
    echo "evaluation=$rev"
    echo "mozi_rl=$(git -C "$mozi" rev-parse HEAD)"
    echo "MotrixLab=$(git -C "$motrix" rev-parse HEAD)"
} > git_commit.txt
native() {
    "$py" -u -c 'import os,sys,runpy; sys.path.append(os.environ["MTX_SITE"]); runpy.run_module(sys.argv.pop(1),run_name="__main__")' "$@"
}
mkdir probe
native wp4_probe "$repo" "$runs" "$base" "$held" "$out/probe" | tee probe.log
"$py" "$repo/eval/wp4_validate.py" "$out/probe"

v1="$runs/stage1b-f0c1250/train/checkpoints/policy_iter2048.onnx"
"$py" "$repo/eval/stage4_split.py" "$repo" "$data/lafan1/reference.zip" "$base" "$held" "$v1" "$out/split.json"
case ${1:---replay} in
    --probe) exit 0 ;;
    --replay)
        prefix="$runs/wp4-335a3b8"
        echo "d170f267782dcee295edb57737d3c7fbc9adb790cacadef20265718e6a69390d  $prefix-h8/train/checkpoints/iter2048/policy.onnx" | sha256sum -c -
        echo "7d0109e1959308c5bb0ab978a0b165693f0f0532146614050c0cbcb0690844a7  $prefix-h16/train/checkpoints/iter2048/policy.onnx" | sha256sum -c - ;;
    --train)
        prefix="$out"
        for h in 8 16; do
            STAGE1_GPU_INDEX="${STAGE1_GPU_INDEX:?select a free device}" bash "$repo/scripts/run_stage1b.sh" "$(basename "$prefix")-h$h" --wp4 "$h"
        done ;;
    *) exit 2 ;;
esac

# Verify all snapshots before launching any comparisons. Training never reads held-out data.
for h in 8 16; do
    arm="$prefix-h$h"
    grep -Fx "policy_horizon=$h" "$arm/git_commit.txt"
    grep -Fx "  horizon: $h" "$arm/train/runner.yaml"
    grep -Fx "  horizon: 12" "$arm/train/runner.yaml"
    cat "$arm/git_commit.txt" >> git_commit.txt
    for step in 1024 2048 3072; do
        snapshot="$arm/train/checkpoints/iter$step"
        (cd "$snapshot" && sha256sum -c sha256.txt)
        echo "h$h/iter$step" >> git_commit.txt
        cat "$snapshot/sha256.txt" >> git_commit.txt
    done
    mkdir "h$h"
    cp "$arm/train/metrics.jsonl" "h$h/"
done
run_pair() {
    local version=$1 suite=$2 arm=$3 policy=$4 config=$5 refs=$6
    local trial="$out/$version/$suite"
    mkdir -p "$trial"
    "$py" "$repo/eval/stage1_tracking.py" "$repo/configs/$config.json" "$policy" "$refs" "$trial/mj_oracle" > "$trial/oracle.log" || return 1
    native wp2_pair "$repo" "$arm" "$out" "$policy" "$refs" "$(mktemp -d "$TMPDIR/wp4-scene.XXXXXX")" "$version" "$suite"
}
jobs=()
for version in v1 h8 h16; do
    arm="$prefix-$version"
    policy="$arm/train/checkpoints/iter2048/policy.onnx"
    if [[ $version == v1 ]]; then policy=$v1; fi
    run_pair "$version" base "$arm" "$policy" stage1 "$base" > "$version-base.log" 2>&1 &
    jobs+=("$!")
    run_pair "$version" held "$arm" "$policy" stage4 "$held" > "$version-held.log" 2>&1 &
    jobs+=("$!")
    if [[ $version != v1 ]]; then
        "$py" "$repo/eval/stage1_tracking.py" "$repo/configs/stage1.json" "$arm/train/checkpoints/iter3072/policy.onnx" "$base" "$out/$version/late" > "$version-late.log" 2>&1 &
        jobs+=("$!")
    fi
done
failed=0
for pid in "${jobs[@]}"; do wait "$pid" || failed=1; done
[[ $failed == 0 ]]
native wp4_compare "$repo" "$prefix" "$base" "$out" | tee compare.log
"$py" "$repo/eval/wp4_figures.py" "$out"
