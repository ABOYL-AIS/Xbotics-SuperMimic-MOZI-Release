#!/usr/bin/env bash
# Disposable single-GPU Colab runtime. No evaluation inputs or external storage.
set -euo pipefail
cd /content
export UV_CACHE_DIR=/content/cache UV_PYTHON_INSTALL_DIR=/content/python TMPDIR=/content
export XDG_CACHE_HOME=/content/cache WARP_CACHE_PATH=/content/cache/warp
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export MUJOCO_GL=egl WANDB_MODE=disabled TORCH_COMPILE_DISABLE=1
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
echo "$gpu"
[[ -n $gpu && $gpu != *$'\n'* ]]
py=/content/venv/bin/python
if [[ $1 == setup ]]; then
    case "$2:$gpu" in
        G4:*PRO*6000*|A100:*A100*|H100:*H100*|L4:*L4) ;;
        *) echo "Unexpected accelerator"; exit 1 ;;
    esac
    echo '09de2c4d7ebb45693c12bd517964ad964b10f0c94ee1b62d173b8e023ae90a2f  train.tar.gz' | sha256sum -c -
    tar xzf train.tar.gz
    sha256sum -c --quiet files.sha256
    sha256sum -c motions.sha256
    uv venv --python 3.12 venv
    uv pip install --quiet --python "$py" --torch-backend cu128 --default-index https://pypi.org/simple \
        -r configs/stage1-requirements.txt ./vendor
    uv pip check --python "$py"
    uv pip freeze --python "$py" > packages.txt
    "$py" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name())'
    echo "$gpu" > card.txt
    exit 0
fi
[[ $gpu == "$(cat card.txt)" ]]
train() (
    arm=$1 seed=$2 iterations=$3
    key=e1-colab59487e0-$arm-$seed
    if [[ $iterations == 100 ]]; then key=smoke; fi
    run=/content/$key
    src=$run/src
    mkdir "$run"
    mkdir "$src"
    cp -R mozi/rl "$src/"
    for dir in tools bam model; do ln -s "/content/mozi/$dir" "$src/$dir"; done
    patch -s -d "$src" -p1 < scripts/patches/cuda-reward-indices.patch
    patch -s -d "$src" -p1 < scripts/patches/wp4-snapshots.patch
    "$py" scripts/e1_patch.py "$src" "$arm"
    export PYTHONPATH="$src:/content/eval" HOME="$run/home" XDG_RUNTIME_DIR="$run/runtime"
    export TMPDIR="$run/tmp" TMP="$run/tmp" TEMP="$run/tmp" WANDB_DIR="$run"
    mkdir -m 700 "$HOME" "$XDG_RUNTIME_DIR" "$TMPDIR"
    args=(--recipe gencoord-moziv1 --seed "$seed" --log-interval 100 --min-free-vram-gb 0
        --cyclic --num-envs 2048 --iterations "$iterations" --wm-batch-size 2048 --wm-num-batches 10
        --policy-batch-size 2048 --replay-ratio 24 --buffer-size 500 --save-interval "$((iterations<1000?iterations:1000))")
    {
        cat revisions.txt
        echo "arm=$arm seed=$seed init=scratch"
        echo "${args[*]}"
        echo "$gpu"
        "$py" --version
        sha256sum scripts/patches/*.patch scripts/e1_*.py eval/stage3_actor.py files.sha256
    } > "$run/git_commit.txt"
    cp packages.txt motions.sha256 "$run/"
    cd "$src"
    start=$SECONDS
    "$py" -u -m rl.tasks.supermimic.train --motion /content/refs --run-dir "$run/train" "${args[@]}" \
        > "$run/train.log" 2>&1 || { tail -25 "$run/train.log"; exit 1; }
    echo "$key seconds=$((SECONDS-start))" | tee "$run/time.txt"
    cd "$run"
    for step in $(seq 1000 1000 "$iterations"); do
        (cd "train/checkpoints/iter$step" && sha256sum -c --quiet sha256.txt)
    done
    if [[ $iterations == 100 ]]; then
        (cd train/checkpoints/iter0100 && sha256sum -c sha256.txt)
        tail -5 train.log
    fi
    tar czf "/content/$key.tgz" train/checkpoints/iter???? train/{metrics.jsonl,status.json,runner.yaml,manifest.json} \
        train.log git_commit.txt time.txt packages.txt motions.sha256
    cd /content
    sha256sum "$key.tgz"
)
if [[ $1 == smoke ]]; then
    train D 42 100
else
    [[ $1 == 42 || $1 == 123 ]]
    seed=$1
    shift
    pids=()
    for arm in "$@"; do
        [[ $arm =~ ^[ABCD]$ ]]
        train "$arm" "$seed" 8000 &
        pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    exit "$rc"
fi
