#!/bin/bash
# Training-side preflight only. Input is a read-only git archive under S7/external.
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -uC
ulimit -c 0
d=$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7
e=${LAB_ENV_ROOT:?}/xbotics-supermimic
u=${LAB_REPO_ROOT:?}/xbotics-supermimic-upstream/uni-s7
rev=${1:?}
key=${2:?}
[[ $rev =~ ^[a-f0-9]{40}$ && $key =~ ^uni-[a-z0-9]+$ ]]
[[ $(stat -f -c %T "$d") == nfs* && $PWD == "$d"/lease/* ]]
[[ ${CUDA_VISIBLE_DEVICES:?} =~ ^[0-9]+$ ]]
src=$d/external/$rev/science
job=$PWD/$key
nvidia-smi && df -h / . "$d"
if [[ $key == uni-g ]]; then
    # Check again after scheduling, before creating a CUDA context.
    for sample in 1 2; do
        card=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,memory.used --format=csv,noheader,nounits)
        [[ $card == "NVIDIA A100 80GB PCIe, "* && ${card##*, } -lt 320 ]]
        busy=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
        [[ -z $busy ]]
        echo "PROBE IDLE $card"
        if [[ $sample == 1 ]]; then sleep 2; fi
    done
fi
mkdir "$job"
cd "$job"
export HOME=$job/home TMPDIR=$d/jobs/t$key XDG_RUNTIME_DIR=$job/runtime
mkdir "$HOME" "$TMPDIR" "$XDG_RUNTIME_DIR" bin
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=$HOME/cache CUDA_CACHE_PATH=$HOME/cuda
export WARP_CACHE_PATH=$HOME/warp TORCH_HOME=$HOME/torch TRITON_CACHE_DIR=$HOME/triton
export TORCHINDUCTOR_CACHE_DIR=$HOME/inductor MPLCONFIGDIR=$HOME/mpl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MUJOCO_GL=disable CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$e/uni-s7:$u/src:$u/tasks/src"
unset MUJOCO_EGL_DEVICE_ID
if ! command -v gcc >/dev/null; then
    # This lease image lacks system development headers. Keep the toolchain private.
    base=$e/uni-tools-s7/gcc11
    export LD_LIBRARY_PATH=$base/support:${LD_LIBRARY_PATH:-}
    for compiler in gcc g++; do
        printf '#!/bin/bash\nexec "%s/usr/bin/%s-11" --sysroot="%s" -B"%s/usr/bin/" "$@"\n' \
          "$base" "$compiler" "$base" "$base" > "bin/$compiler"
        chmod u+x "bin/$compiler"
    done
    ln -s gcc bin/cc
    ln -s g++ bin/c++
    ln -s /usr/lib/x86_64-linux-gnu/libcuda.so.1 bin/libcuda.so
    export CC=$job/bin/gcc CXX=$job/bin/g++ PATH=$job/bin:$base/usr/bin:$PATH
    export LIBRARY_PATH=$job/bin TRITON_LIBCUDA_PATH=$job/bin
    "$CXX" --version
    openssl version
    printf '#include <omp.h>\n#include <vector>\n' | "$CXX" -x c++ -fopenmp -shared -fPIC - -o bin/check.so
fi
if [[ -n ${WARP_PROBE_CACHE:-} ]]; then
    [[ $WARP_PROBE_CACHE =~ ^uni-[a-z0-9]+$ ]]
    cp -R "../$WARP_PROBE_CACHE/home/warp" "$WARP_CACHE_PATH"
fi
echo "$rev" > git_commit.txt
if [[ $key == uni-e || $key == uni-f || $key == uni-g ]]; then
    if [[ $key == uni-f ]]; then
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        echo "process allocator: $PYTORCH_CUDA_ALLOC_CONF"
    fi
    if [[ $key != uni-g ]]; then
        cp -R ../uni-d/home/{inductor,triton} "$HOME/"
    fi
    "$e/baseline/bin/python" -Bu "$src/s7_uni.py" resume
    sha256sum git_commit.txt last.pt ckpt_000006.pt ckpt_000012.pt resume.json > done.sha256
    sha256sum -c done.sha256
    exit 0
fi
"$e/baseline/bin/python" -Bu "$src/s7_uni.py" gpu
sha256sum git_commit.txt ckpt_000002.pt goals.npy ema.pt ema.onnx result-probe.json > done.sha256
sha256sum -c done.sha256
