#!/bin/bash
# Runs inside one pre-allocated lab job, or offline with --dry-run/--verify/--seal.
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -u
ulimit -c 0
d=$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7
e=${LAB_ENV_ROOT:?}/xbotics-supermimic
u=${LAB_REPO_ROOT:?}/xbotics-supermimic-upstream/uni-s7
[[ $1 =~ ^[a-f0-9]{40}$ && $2 =~ ^(42|123|456)$ && $(stat -f -c %T "$d") == nfs* ]]
src=$d/external/$1/science
[[ $src/s7_uni_train.sh -ef ${BASH_SOURCE[0]} ]]
export HOME=$d/home TMPDIR=$d/tmp
case "$3" in
  --run)
    [[ $# == 3 && $PWD == "$d"/lease/* && ${CUDA_VISIBLE_DEVICES:?} =~ ^[0-9]+$ ]]
    nvidia-smi && df -h / . "$d"
    [[ ! -e $d/jobs/uni-$2 ]]
    runtime=$(mktemp -d "$d/tmp/uni-$2.XXXXXXXX")
    export HOME=$runtime/home TMPDIR=$runtime/tmp XDG_RUNTIME_DIR=$runtime/runtime
    mkdir -m 700 "$HOME" "$TMPDIR" "$XDG_RUNTIME_DIR"
    ;;
  --dry-run|--verify|--seal) export CUDA_VISIBLE_DEVICES="" ;;
  *) exit 2 ;;
esac
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=$HOME/cache CUDA_CACHE_PATH=$HOME/cuda
export WARP_CACHE_PATH=$HOME/warp TORCH_HOME=$HOME/torch TRITON_CACHE_DIR=$HOME/triton
export TORCHINDUCTOR_CACHE_DIR=$HOME/inductor MPLCONFIGDIR=$HOME/mpl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MUJOCO_GL=disable CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$e/uni-s7:$u/src:$u/tasks/src"
unset MUJOCO_EGL_DEVICE_ID
exec "$e/baseline/bin/python" -Bu "$src/s7_uni_train.py" "$@"
