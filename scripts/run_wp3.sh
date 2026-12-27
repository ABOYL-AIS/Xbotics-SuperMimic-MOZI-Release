#!/usr/bin/env bash
# Run from the configured lab environment. All generated files live on NFS.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse HEAD)
pkg=xbotics-supermimic
ven="$LAB_ENV_ROOT/$pkg"
deps="$LAB_REPO_ROOT/$pkg-upstream"
data="$LAB_DATA_ROOT/$pkg"
runs="$LAB_OUT_ROOT/$pkg"
tag=${1:-wp3-${rev:0:7}-$(date -u +%Y%m%dT%H%M%SZ)}
[[ $tag =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
out="$runs/$tag"
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
df -h / .
for d in "$repo" "$runs" "$ven" "$data" "$deps"; do [[ $(findmnt -T "$d" -no FSTYPE) == nfs* ]]; done
export UV_CACHE_DIR="$ven/cache/uv" PIP_CACHE_DIR="$ven/cache/pip" HF_HOME="$ven/cache/hf" TORCH_HOME="$ven/cache/torch" TMPDIR="$ven/tmp"
export XDG_CACHE_HOME="$ven/cache" XDG_CONFIG_HOME="$ven/config" XDG_STATE_HOME="$ven/state" XDG_DATA_HOME="$ven/data"
export CUDA_CACHE_PATH="$ven/cache/cuda" __GL_SHADER_DISK_CACHE_PATH="$ven/cache/egl" MPLCONFIGDIR="$ven/cache/mpl"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
py="$ven/baseline/bin/python"
mozi="$deps/mozi-stage1"
for d in "$repo" "$mozi"; do [[ -z $(git -C "$d" status --porcelain) ]]; done
[[ $(git -C "$mozi" rev-parse HEAD) == db66e771ed8fef0f0d43f0baf0d59b09a45539a8 ]]
export PYTHONPATH="$mozi"
mkdir "$out"
cd "$out"
{
    echo "project=$rev"
    echo "mozi_rl=$(git -C "$mozi" rev-parse HEAD)"
    for key in 13e1393 1d79720 264ae30; do
        id=$(git -C "$repo" rev-parse --verify "$key^{commit}")
        echo "input=$id"
    done
    "$py" --version
} > git_commit.txt
"$py" "$repo/eval/wp3_replay.py" "$out"
"$py" "$repo/eval/wp3_film.py" "$out"
env -u PYTHONPATH "$ven/wp1-video/bin/python" "$repo/eval/wp3_check.py" "$out"
