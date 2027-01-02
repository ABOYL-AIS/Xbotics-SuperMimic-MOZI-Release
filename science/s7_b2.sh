#!/usr/bin/env bash
# Invoke in a clean, pinned scientific checkout. Never allocate a device here.
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -u
ulimit -c 0
rev=${1:?}
mode=${2:?}
[[ $# == 2 && $rev =~ ^[0-9a-f]{40}$ ]]
D=$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7
[[ $(findmnt -T "$D" -no FSTYPE) == nfs* ]]
export HOME="$D/home" TMPDIR="$D/tmp" TMP="$D/tmp" TEMP="$D/tmp"
export WANDB_MODE=disabled WARP_CACHE_PATH="$D/tmp/b2warp" MPLCONFIGDIR="$D/tmp/mpl"
export XDG_CACHE_HOME="$D/home/cache" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")/.."
[[ $(git rev-parse HEAD) == "$rev" && -z $(git status --porcelain) ]]
U=${LAB_REPO_ROOT:?}/xbotics-supermimic-upstream/mozi-stage1
[[ $(git -C "$U" rev-parse HEAD) == db66e771ed8fef0f0d43f0baf0d59b09a45539a8 ]]
case "$mode" in
  cpu)
    t=$(mktemp -d "$D/tmp/b2-cpu.XXXXXXXX")
    echo "CPU run $t"
    bash science/s7_cpu.sh science/s7_b2_train.py cpu "$rev" "$t/probe" | tee "$t/run.log"
    bash science/s7_cpu.sh science/s7_b2_parity.py "$t/probe" | tee "$t/parity.log"
    ;;
  gpu-probe|train|train4080)
    [[ ${AIS242_B2_APPROVED:-} == "$mode@$rev" && ${CUDA_VISIBLE_DEVICES:?} =~ ^[0-9]+$ ]]
    if [[ $mode == train4080 ]]; then [[ ${AIS242_FORMAL_RELEASE:-} == "$rev" ]]; fi
    python3 -B science/s7_b2_gpu.py "$mode"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.used,utilization.gpu --format=csv
    df -h / .
    key=b2-probe4080-42
    if [[ $mode == train ]]; then key=b2-run3-42; fi
    if [[ $mode == train4080 ]]; then key=b2-run4080-42; fi
    # Different NFS UIDs may write jobs/ but not the original node4090 cache.
    scratch=$(mktemp -d "$D/jobs/.$key.tmp.XXXXXXXX")
    mkdir "$scratch/home" "$scratch/tmp"
    export HOME="$scratch/home" TMPDIR="$scratch/tmp" TMP="$scratch/tmp" TEMP="$scratch/tmp"
    export XDG_CACHE_HOME="$HOME/cache" WARP_CACHE_PATH="$TMPDIR/b2warp" MPLCONFIGDIR="$TMPDIR/mpl"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID MUJOCO_GL=disable PYTHONPATH="$PWD/science:$U"
    export CUDA_CACHE_PATH="$TMPDIR/b2cuda" TORCH_HOME="$HOME/torch"
    export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/b2inductor" TRITON_CACHE_DIR="$TMPDIR/b2triton"
    sandbox=(bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --bind "$D" "$D" --bind "$TMPDIR" /tmp --)
    # The 4080 modes are container-only. Never fall back from bwrap on either bare host.
    if [[ $mode != train ]]; then
      [[ -f /.dockerenv && -n ${TMUX:-} ]]
      sandbox=()
    fi
    "${sandbox[@]}" \
      "${LAB_ENV_ROOT:?}/xbotics-supermimic/baseline/bin/python" -Bu \
      science/s7_b2_train.py "$mode" "$rev" "$D/jobs/$key"
    ;;
  *) exit 2 ;;
esac
