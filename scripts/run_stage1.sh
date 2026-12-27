#!/usr/bin/env bash
# Linux/NFS, from a tmux shell with the LAB_* environment loaded.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
sha=$(git -C "$repo" rev-parse HEAD)
run_id=${1:-stage1-${sha:0:7}-$(date -u +%Y%m%dT%H%M%SZ)}
[[ $run_id =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
pkg=xbotics-supermimic
ven="$LAB_ENV_ROOT/$pkg"
deps="$LAB_REPO_ROOT/$pkg-upstream"
data="$LAB_DATA_ROOT/$pkg"
runs="$LAB_OUT_ROOT/$pkg"
run="$runs/$run_id"
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
df -h / "$LAB_OUT_ROOT"
for path in "$LAB_ENV_ROOT" "$LAB_REPO_ROOT" "$LAB_DATA_ROOT" "$LAB_OUT_ROOT"; do
    case $(findmnt -T "$path" -no FSTYPE) in nfs|nfs4) ;; *) echo "LAB storage must be mounted on NFS" >&2; exit 1;; esac
done
test -z "$(git -C "$repo" status --porcelain)"
mkdir -p "$ven" "$deps" "$data/lafan1" "$runs"
mkdir "$run"
export UV_CACHE_DIR="$ven/cache/uv" PIP_CACHE_DIR="$ven/cache/pip" TMPDIR="$ven/tmp"
export HF_HOME="$ven/cache/hf" TORCH_HOME="$ven/cache/torch" UV_PYTHON_INSTALL_DIR="$ven/python"
export UV_PYTHON_BIN_DIR="$ven/bin" XDG_CACHE_HOME="$ven/cache" XDG_CONFIG_HOME="$ven/config"
export XDG_DATA_HOME="$ven/data" XDG_STATE_HOME="$ven/state" WARP_CACHE_PATH="$ven/cache/warp"
export CUDA_CACHE_PATH="$ven/cache/cuda" NUMBA_CACHE_DIR="$ven/cache/numba" MPLCONFIGDIR="$ven/cache/mpl"
export TORCH_EXTENSIONS_DIR="$ven/cache/extensions" TORCHINDUCTOR_CACHE_DIR="$ven/cache/inductor" TRITON_CACHE_DIR="$ven/cache/triton"
export UV_LINK_MODE=hardlink PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export TORCH_COMPILE_DISABLE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 WANDB_MODE=disabled
export WANDB_DIR="$run" GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0
mkdir -p "$TMPDIR" "$UV_PYTHON_BIN_DIR"
mozi="$deps/mozi-stage1"
bam="$deps/bam-stage1"
mozi_rev=db66e771ed8fef0f0d43f0baf0d59b09a45539a8
bam_rev=62bd8ce12154340be97e06f7f41a0ca8f116d967
archive="$data/lafan1/reference.zip"
setup_checkout() {
    local dir=$1 url=$2 rev=$3
    if [[ ! -e $dir ]]; then
        git init -q "$dir"
        git -C "$dir" remote add origin "$url"
    fi
    if ! git -C "$dir" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$dir" fetch --depth 1 --filter=blob:none "$url" "$rev"
        if [[ $dir == "$mozi" ]]; then
            git -C "$dir" sparse-checkout set --no-cone '/rl/' '!/rl/runs/' '!**/motion_reference/' '/model/' '/bam/' '/tools/' '!/tools/sample_motion/' '/README.md' '/LICENSE'
        fi
        git -C "$dir" checkout --detach "$rev"
    fi
    [[ $(git -C "$dir" rev-parse HEAD) == "$rev" ]]
    [[ -z $(git -C "$dir" status --porcelain --untracked-files=normal) ]]
}
uv="$ven/uv-tool/bin/uv"
py="$ven/baseline/bin/python"
(
    flock 9
    setup_checkout "$mozi" https://github.com/ZhibanpandaRobot/mozi_rl.git "$mozi_rev"
    setup_checkout "$bam" https://github.com/Rhoban/bam.git "$bam_rev"
    if [[ ! -x $uv ]]; then
        python3 -m pip --isolated install --disable-pip-version-check --no-cache-dir --target "$ven/uv-tool" uv==0.13.14
    fi
    if [[ ! -x $py ]]; then
        "$uv" python install 3.12.16
        "$uv" venv --python 3.12.16 "$ven/baseline"
    fi
    "$uv" pip install --python "$py" --torch-backend cu128 --default-index https://pypi.org/simple \
        -r "$repo/configs/stage1-requirements.txt" "$bam"
    "$uv" pip check --python "$py"
    if [[ ! -f $archive ]]; then
        download=$(mktemp "$data/lafan1/download.XXXXXX")
        curl -fsSL --retry 2 https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/94084601bacdf9cc3764b5c73daaeccae6035fac/lafan1/lafan1.zip -o "$download"
        echo "ea918082b500a5d158e9d3aa39039df04cd42e25f5c02fe8f7e88e8e9365a977  $download" | sha256sum -c -
        mv "$download" "$archive"
    fi
) 9>"$ven/stage1-setup.lock"
export PYTHONPATH="$mozi"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
card=${STAGE1_GPU_INDEX:?set STAGE1_GPU_INDEX to a GPU with at least 6 GiB free}
read -r uuid free < <(nvidia-smi -i "$card" --query-gpu=uuid,memory.free --format=csv,noheader,nounits | tr -d ,)
[[ $free -ge 6144 ]]
export CUDA_VISIBLE_DEVICES="$uuid"
{
    echo "project=$sha"
    echo "branch=$(git -C "$repo" branch --show-current)"
    echo "mozi_rl=$mozi_rev"
    echo "bam=$bam_rev"
    echo "gpu_index=$card"
    date -u '+utc=%Y-%m-%dT%H:%M:%SZ'
    "$py" --version
} > "$run/git_commit.txt"
config="$repo/configs/stage1.json"
refs="$data/$run_id"
cd "$mozi"
"$py" -m rl.scripts.doctor --require-bam > "$run/doctor.json"
"$py" "$repo/scripts/retarget_stage1.py" "$config" "$archive" "$refs" > "$run/retarget.log"
cp "$refs/quality.json" "$run/quality.json"
"$py" -u "$repo/scripts/train_stage1.py" --motion "$refs" --run-dir "$run/train" \
    --recipe gencoord-moziv1 --seed 42 --no-cyclic --num-envs 128 --iterations 1024 \
    --wm-batch-size 256 --wm-num-batches 2 --policy-batch-size 256 --replay-ratio 12 \
    --buffer-size 256 --log-interval 32 --save-interval 1024 --min-free-vram-gb 0 \
    > "$run/train.log" 2>&1
(cd "$run/train" && sha256sum actor.pt world_model.pt policy.onnx > "$run/checkpoints.sha256")
"$py" "$repo/eval/stage1_tracking.py" "$config" "$run/train/policy.onnx" "$refs" "$run/eval" > "$run/eval.log"
cat "$run/eval.log"
