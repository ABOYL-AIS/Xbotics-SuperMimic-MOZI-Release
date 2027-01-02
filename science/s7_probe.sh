#!/usr/bin/env bash
# Run once on one scheduler-assigned GPU. This entry point cannot start a formal job.
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -u
ulimit -c 0
rev=$1
[[ $rev =~ ^[0-9a-f]{40}$ && ${CUDA_VISIBLE_DEVICES:?} =~ ^[0-9]+$ ]]
d=$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7
src=$d/releases/$rev
[[ $(stat -f -c %T "$d") == nfs* && $PWD == "$d"/lease/* ]]
# Bare-metal jobs may only pass --out-dir. Resolve the dedicated job directory
# and reject an unsafe or occupied destination before any rollout.
output=${GPUQ_OUTPUT:-"$PWD/jobs/probe-$rev"}
[[ $output == "$PWD/jobs/probe-$rev" && -d $output && -w $output ]] || exit 2
[[ $(realpath "$output") == "$output" && ! -e $output/receipt.txt && ! -L $output/receipt.txt ]] || exit 2
nvidia-smi && df -h / .
run=$PWD/probe-$rev
mkdir "$run"
# NVRTC limits the length of temporary paths. Use this revision's short NFS scratch.
export HOME=$run/home TMPDIR=$d/tmp/p${rev:0:12} XDG_RUNTIME_DIR=$run/runtime
export TMP=$TMPDIR TEMP=$TMPDIR
mkdir -p "$HOME" "$TMPDIR" "$XDG_RUNTIME_DIR"
export XDG_CACHE_HOME=$HOME/cache CUDA_CACHE_PATH=$HOME/cuda WARP_CACHE_PATH=$HOME/warp
export TORCH_HOME=$HOME/torch TRITON_CACHE_DIR=$HOME/triton TORCHINDUCTOR_CACHE_DIR=$HOME/inductor
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MUJOCO_GL=disable CUDA_DEVICE_ORDER=PCI_BUS_ID
unset MUJOCO_EGL_DEVICE_ID
export PYTHONPATH="$src:$src/science"
py=${LAB_ENV_ROOT:?}/xbotics-supermimic/baseline/bin/python
(cd "$src" && sha256sum -c SHA256SUMS --quiet)
cd "$run"
echo "$rev" > git_commit.txt
sha256sum < "$src/SHA256SUMS" > source.sha256
for arm in ppo sm; do
    mkdir -p "$run/$arm"
    for phase in first resume; do
        mkdir "$run/$arm/$phase"
        cd "$run/$arm/$phase"
        if [[ $phase == resume ]]; then cp ../first/latest.pt latest.pt; fi
        echo "BEGIN $arm $phase" "$(date -u +%FT%TZ)"
        time "$py" -Bu "$src/science/s7_probe.py" "$arm" "$phase" "$rev"
        sha256sum latest.pt policy.onnx probe.json > done.sha256
    done
done
cd "$run"
sha256sum git_commit.txt source.sha256 */*/done.sha256 */resume/reference.pt > done.sha256
(set -C; cat done.sha256 > "$output/receipt.txt")
cmp done.sha256 "$output/receipt.txt"
