#!/bin/bash
# Dedicated, single-use NFS directories. No imports from another worktree.
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -uC
ulimit -c 0
rev=$1
d=$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7
[[ $# == 2 && $rev =~ ^[0-9a-f]{40}$ && $PWD == "$d"/lease/* ]]
[[ $(stat -f -c %T "$d") == nfs* && ${CUDA_VISIBLE_DEVICES:?} =~ ^[0-9]+$ ]]
case "$2" in
    probe) key=sm512-probe-$rev; args=(--probe "$rev");;
    42|123|456) key=sm512-$2; args=(--run "$rev" --seed "$2");;
    *) exit 2;;
esac
src=$d/external/$rev/science
repo=${LAB_REPO_ROOT:?}/Xbotics-SuperMimic-MOZI-Release
out=${GPUQ_OUTPUT:-"$PWD/jobs/$key"}
[[ $out == "$PWD/jobs/$key" && -d $out && -w $out && $(realpath "$out") == "$out" ]]
[[ ! -e $out/receipt.txt && ! -L $out/receipt.txt && $src/s7_sm512.sh -ef ${BASH_SOURCE[0]} ]]
export HOME=$d/home TMPDIR=$d/tmp
for f in s7_sm512.py s7_sm512.json s7_sm512.sh; do
    git -C "$repo" show "$rev:science/$f" | cmp - "$src/$f"
done
nvidia-smi && df -h / . "$d"
job=$d/jobs/$key
mkdir "$job"
runtime=$(mktemp -d "$d/tmp/w512.XXXXXXXX")
export HOME=$runtime/home TMPDIR=$runtime/t XDG_RUNTIME_DIR=$runtime/runtime
export TMP=$TMPDIR TEMP=$TMPDIR
mkdir "$HOME" "$TMPDIR" "$XDG_RUNTIME_DIR"
export XDG_CACHE_HOME=$HOME/cache CUDA_CACHE_PATH=$HOME/cuda WARP_CACHE_PATH=$HOME/warp
export TORCH_HOME=$HOME/torch TRITON_CACHE_DIR=$HOME/triton TORCHINDUCTOR_CACHE_DIR=$HOME/inductor
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MUJOCO_GL=disable CUDA_DEVICE_ORDER=PCI_BUS_ID
unset MUJOCO_EGL_DEVICE_ID PYTHONPATH
cd "$job"
echo "$rev" > git_commit.txt
"${LAB_ENV_ROOT:?}/xbotics-supermimic/baseline/bin/python" -Bu "$src/s7_sm512.py" "${args[@]}"
sha256sum -c done.sha256
cat done.sha256 > "$out/receipt.txt"
cmp done.sha256 "$out/receipt.txt"
