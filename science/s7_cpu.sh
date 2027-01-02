#!/usr/bin/env bash
set -eo pipefail
source "${LAB_ENV_FILE:?set LAB_ENV_FILE to the remote environment script}"
set -u
cd "$(dirname "$0")/.."
repo=$PWD
U=$LAB_REPO_ROOT/xbotics-supermimic-upstream
E=$LAB_ENV_ROOT/xbotics-supermimic
S=${LAB_OUT_ROOT:?}/xbotics-supermimic/sci-bench/s7
[[ $(findmnt -T "$S" -no FSTYPE) == nfs* ]]
[[ $(git -C "$U/mozi-stage1" rev-parse HEAD) == db66e771ed8fef0f0d43f0baf0d59b09a45539a8 ]]
[[ $(git -C "$U/MotrixLab-stage0" rev-parse HEAD) == d72338a0da1c877b754a4688b49d59917bd8a731 ]]
export HOME=$S/home TMPDIR=$S/tmp TMP=$S/tmp TEMP=$S/tmp XDG_RUNTIME_DIR=$S/runtime
mkdir -p "$HOME" "$TMPDIR" "$XDG_RUNTIME_DIR"
ulimit -c 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl
export MTX_SITE="$E/stage0/lib/python3.12/site-packages"
export PYTHONPATH="$repo/eval:$repo/scripts:$repo/science:$U/mozi-stage1:$U/MotrixLab-stage0/motrix_env_core/src:$U/MotrixLab-stage0/motrix_env_motrixsim/src:$MTX_SITE"
devices=(--dev-bind /dev /dev)
if [[ ${1:-} == science/s7_b2_eval.py ]]; then
    devices=(--dev /dev)
    export MUJOCO_GL=disable
fi
exec bwrap --ro-bind / / "${devices[@]}" --proc /proc --bind "$S" "$S" --bind "$TMPDIR" /tmp -- "$E/baseline/bin/python" -Bu "$@"
