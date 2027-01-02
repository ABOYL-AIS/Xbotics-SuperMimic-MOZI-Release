#!/usr/bin/env bash
set -eo pipefail
source "${LAB_ENV_FILE:?set LAB_ENV_FILE to the remote environment script}"
set -u
ulimit -c 0
arm=$1 seed=$2 revision=$3
[[ $arm =~ ^(sm|ppo|mx|dr|short|kl|ua-sm|ua-ppo|scale-ppo|scale-sm|native|curr-sm|rev-sm|slip-sm|dual-sm)$ && $seed =~ ^(42|123|456)$ && $revision =~ ^[a-f0-9]{40}$ ]]
S=${LAB_OUT_ROOT:?}/xbotics-supermimic/sci-bench
if [[ $arm =~ ^(dr|short|kl)$ ]]; then S=$S/s3; fi
if [[ $arm =~ ^(ua-|scale-|native) ]]; then S=$S/s4; fi
if [[ $arm =~ ^(curr-sm|rev-sm)$ ]]; then S=$S/s5; fi
if [[ $arm =~ ^(slip-sm|dual-sm)$ ]]; then S=$S/s6; fi
job=$S/jobs/$arm-$seed
[[ ! -e "$job/done.sha256" ]]
E=${LAB_ENV_ROOT:?}/xbotics-supermimic
U=${LAB_REPO_ROOT:?}/xbotics-supermimic-upstream
nvidia-smi && df -h / .
[[ $(stat -f -c %T "$S") == nfs* ]]
[[ -n ${CUDA_VISIBLE_DEVICES:-} ]]
export HOME=$job/home TMPDIR=$job/tmp TEMP=$job/tmp TMP=$job/tmp XDG_RUNTIME_DIR=$job/runtime
mkdir -p "$HOME" "$TMPDIR" "$XDG_RUNTIME_DIR"
export XDG_CACHE_HOME=$job/home/cache CUDA_CACHE_PATH=$job/home/cuda WARP_CACHE_PATH=$job/home/warp
export TORCH_HOME=$job/home/torch TRITON_CACHE_DIR=$job/home/triton TORCHINDUCTOR_CACHE_DIR=$job/home/inductor
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_COMPILE_DISABLE=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
unset MUJOCO_EGL_DEVICE_ID
if [[ $S == */s[3456] ]]; then export MUJOCO_GL=disable; fi
cd "$job"
printf '%s %s %s %s %s\n' "$revision" "$arm" "$seed" "$(hostname)" "$(date -u +%FT%TZ)" >> git_commit.txt
src=$S/releases/$revision
(cd "$src" && sha256sum -c SHA256SUMS --quiet)
export PYTHONPATH="$src:$src/science:$src/eval:$U/MotrixLab-stage0/motrix_env_core/src:$U/MotrixLab-stage0/motrix_env_motrixsim/src"
export MTX_SITE="$E/stage0/lib/python3.12/site-packages"
"$E/baseline/bin/python" -Bu "$src/science/train.py" "$arm" "$seed" "$revision"
nodes=()
if [[ $arm == scale-* ]]; then
    nodes=(nodes/{12582912,25165824}/policy.onnx)
    if [[ $arm == scale-ppo ]]; then nodes+=(nodes/{50331648,100663296}/policy.onnx); fi
fi
sha256sum latest.pt policy.onnx train.jsonl git_commit.txt "${nodes[@]}" > done.next
mv done.next done.sha256
if [[ -n ${GPUQ_OUTPUT:-} ]]; then
    mkdir -p "$GPUQ_OUTPUT"
    cp done.sha256 "$GPUQ_OUTPUT/receipt.txt"
fi
