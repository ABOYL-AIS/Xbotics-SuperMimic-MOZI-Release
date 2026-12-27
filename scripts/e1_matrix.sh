#!/usr/bin/env bash
# Inside tmux on the NFS host. Usage: bash scripts/e1_matrix.sh e1 <idle index> [...]
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
tag=${1:?expected e1}
shift
cards=("$@")
[[ $tag == e1 && $# -ge 1 && $# -le 4 ]]
runs="$LAB_OUT_ROOT/xbotics-supermimic"
for d in "$repo" "$runs" "$LAB_ENV_ROOT/xbotics-supermimic/tmp"; do
    [[ $(findmnt -T "$d" -no FSTYPE) == nfs* ]]
done
export TMPDIR="$LAB_ENV_ROOT/xbotics-supermimic/tmp"
test -z "$(git status --porcelain)"
[[ $(printf '%s\n' "${cards[@]}" | sort -u | wc -l) -eq $# ]]
model=
for gpu in "${cards[@]}"; do
    [[ $gpu =~ ^[0-9]+$ ]]
    name=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader)
    [[ -z $model || $model == "$name" ]]
    model=$name
done
[[ ! -L "$runs/e1" ]]
mkdir -p "$runs/e1"
for seed in 42 123; do
    for arm in A B C D; do
        run="$runs/e1/e1-$arm-$seed"
        [[ ! -e $run && ! -L $run && ! -e $run.log && ! -L $run.log ]] || {
            echo "Refusing to overwrite $run" >&2
            exit 1
        }
    done
done
arms=(A B C D)
for seed in 42 123; do
    for ((i=0;i<4;i+=${#cards[@]})); do
        nvidia-smi && df -h / .
        for ((j=0;j<${#cards[@]} && i+j<4;j++)); do
            used=$(nvidia-smi -i "${cards[j]}" --query-compute-apps=pid --format=csv,noheader)
            [[ -z $used ]] || { echo "occupied GPU ${cards[j]}, stopping"; exit 1; }
        done
        pids=()
        for ((j=0;j<${#cards[@]} && i+j<4;j++)); do
            arm=${arms[i+j]}
            run=$tag-$arm-$seed
            STAGE1_GPU_INDEX=${cards[j]} bash scripts/run_stage1b.sh "$run" --e1 "$arm" "$seed" \
                > "$runs/$tag/$run.log" 2>&1 &
            pids+=("$!")
        done
        rc=0
        for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
        df -h / .
        [[ $rc == 0 ]] || exit "$rc"
    done
done
bash scripts/run_e1.sh evaluate "$tag"
