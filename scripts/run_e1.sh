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
export CUDA_VISIBLE_DEVICES=""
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
case "${1:-}" in
    evaluate) kind=eval ;;
    cpu|report) kind=$1 ;;
    *) exit 2 ;;
esac
[[ ! -L "$runs/e1" ]]
mkdir -p "$runs/e1"
out=$(mktemp -d "$runs/e1/$kind-XXXXXX")
export HOME="$out/home" XDG_RUNTIME_DIR="$out/runtime" TMPDIR="$out/tmp"
mkdir -m 700 "$HOME" "$XDG_RUNTIME_DIR" "$TMPDIR"
export TMP="$TMPDIR" TEMP="$TMPDIR" CUDA_CACHE_PATH="$ven/cache/cuda" WARP_CACHE_PATH="$ven/cache/warp"
export NUMBA_CACHE_DIR="$ven/cache/numba" TRITON_CACHE_DIR="$ven/cache/triton" TORCHINDUCTOR_CACHE_DIR="$ven/cache/inductor"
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
record="$repo/eval/records/stage1-fdc2717"
[[ $(find "$base" -maxdepth 1 -name '*.npz' -type f | wc -l) -eq 5 ]]
(cd "$base" && jq -r '.[] | "\(.sha256)  \(.clip).npz"' "$record/quality.json" | sha256sum -c -)
v1="$runs/stage1b-f0c1250/train/checkpoints/policy_iter2048.onnx"
prepare() {
    src="$out/$1"
    mkdir "$src"
    cp -R "$mozi/rl" "$src/"
    for dir in tools model bam; do ln -s "$mozi/$dir" "$src/$dir"; done
    patch -s -d "$src" -p1 < "$repo/scripts/patches/cuda-reward-indices.patch"
    "$py" "$repo/scripts/e1_patch.py" "$src" "$1"
}
batch() {
    local phase=$1 seed=$2 arm key run pid rc=0
    local -a pids=()
    for arm in A B C D; do
        key=$arm-$seed
        run="$prefix-$key"
        if [[ $phase == select ]]; then
            native e1_select "$arm" "$seed" "$repo/configs/stage1.json" "$base" "$run" "$out/$key" > "$key.select.log" 2>&1 &
        else
            native e1_pair "$arm" "$repo" "$out/$key" "$run" "$base" "$held" "$runs/wp1-009d456/refs" > "$key.eval.log" 2>&1 &
        fi
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    return "$rc"
}
case "$1" in
    evaluate)
        tag=${2:?matrix tag}
        # Drive and CLI returns live under e1/. Keep native matrix tags readable.
        if [[ $tag == e1 ]]; then
            prefix="$runs/e1/e1"
        else
            [[ $tag =~ ^(e1/)?e1-[a-zA-Z0-9._-]+$ ]] || exit 2
            prefix="$runs/$tag"
        fi
        for seed in 42 123; do
            for arm in A B C D; do
                run="$prefix-$arm-$seed"
                cat "$run/git_commit.txt" >> git_commit.txt
                for step in {1000..8000..1000}; do
                    (cd "$run/train/checkpoints/iter$step" && sha256sum -c sha256.txt)
                done
            done
            batch select "$seed"
        done
        sha256sum {A,B,C,D}-{42,123}/selection.json > locked.sha256
        sha256sum locked.sha256 >> git_commit.txt
        "$py" "$repo/eval/stage4_split.py" "$repo" "$data/lafan1/reference.zip" "$base" "$held" "$v1" split.json
        for seed in 42 123; do
            sha256sum -c locked.sha256
            batch pair "$seed"
        done
        sha256sum -c locked.sha256
        "$py" "$repo/eval/e1_report.py" matrix "$out" "$out-report" ;;
    report)
        [[ $2 =~ ^(e1-[a-zA-Z0-9._-]+|e1/cpu-[a-zA-Z0-9]+)$ ]]
        native e1_checks "$repo" "$base" "$runs"
        "$py" "$repo/eval/e1_report.py" cpu "$runs/$2" "$out/report" ;;
    cpu)
        for arm in A B C D; do prepare "$arm"; done
        PYTHONPATH="$out/C:$PYTHONPATH" native e1_ledger "$runs" "$base" "$out"
        for arm in A B C D; do
            PYTHONPATH="$out/$arm:$PYTHONPATH" native e1_test "$arm" "$base" "$out" "$v1"
        done
        "$py" "$repo/eval/e1_report.py" cpu "$out" "$out-report" ;;
    *) exit 2 ;;
esac
