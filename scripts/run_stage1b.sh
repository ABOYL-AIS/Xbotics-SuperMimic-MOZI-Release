#!/usr/bin/env bash
# Continue the B checkpoint with its pinned motion files, model and toolchain.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
sha=$(git -C "$repo" rev-parse HEAD)
pkg=xbotics-supermimic
ven="$LAB_ENV_ROOT/$pkg"
upstream="$LAB_REPO_ROOT/$pkg-upstream/mozi-stage1"
base=stage1-fdc2717
refs="$LAB_DATA_ROOT/$pkg/$base"
runs="$LAB_OUT_ROOT/$pkg"
tag=${1:-stage1b-${sha:0:7}-$(date -u +%Y%m%dT%H%M%SZ)}
[[ $tag =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
run="$runs/$tag"
if [[ ${2:-} == --e1 ]]; then
    [[ -d "$runs/e1" && ! -L "$runs/e1" ]]
    run="$runs/e1/$tag"
fi
py="$ven/baseline/bin/python"
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
df -h / "$runs"
for path in "$ven" "$runs" "$refs" "$upstream"; do
    [[ $(findmnt -T "$path" -no FSTYPE) == nfs* ]]
done
test -z "$(git -C "$repo" status --porcelain)"
test -z "$(git -C "$upstream" status --porcelain)"
[[ $(git -C "$upstream" rev-parse HEAD) == db66e771ed8fef0f0d43f0baf0d59b09a45539a8 ]]
export UV_CACHE_DIR="$ven/cache/uv" PIP_CACHE_DIR="$ven/cache/pip" HF_HOME="$ven/cache/hf" TORCH_HOME="$ven/cache/torch" TMPDIR="$ven/tmp"
export XDG_CACHE_HOME="$ven/cache" XDG_CONFIG_HOME="$ven/config" XDG_DATA_HOME="$ven/data" XDG_STATE_HOME="$ven/state"
export CUDA_CACHE_PATH="$ven/cache/cuda" WARP_CACHE_PATH="$ven/cache/warp" TRITON_CACHE_DIR="$ven/cache/triton"
export NUMBA_CACHE_DIR="$ven/cache/numba" MPLCONFIGDIR="$ven/cache/mpl" TORCH_EXTENSIONS_DIR="$ven/cache/extensions" TORCHINDUCTOR_CACHE_DIR="$ven/cache/inductor"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MUJOCO_GL=egl WANDB_MODE=disabled TORCH_COMPILE_DISABLE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
card=${STAGE1_GPU_INDEX:?select a GPU with at least 12 GiB free}
read -r uuid free < <(nvidia-smi -i "$card" --query-gpu=uuid,memory.free --format=csv,noheader,nounits | tr -d ,)
[[ $free -ge 12288 ]]
export CUDA_VISIBLE_DEVICES="$uuid"
cd "$repo"
echo 'aa05463321c87eb7a608d93d81b295b271891b8b56395f82b928e8f7fc4464e5  configs/stage1.json' | sha256sum -c -
record="$repo/eval/records/$base"
(cd "$runs/$base/train" && sha256sum -c "$record/checkpoints.sha256" &&
    echo 'b803d686b0f4c63a64fd8abf6073ae181fc5a52fb9e7d2d5f70734137b3f4c09  critic.pt' | sha256sum -c -)
test "$(find "$refs" -maxdepth 1 -name '*.npz' -type f | wc -l)" -eq 5
(cd "$refs" && jq -r '.[] | "\(.sha256)  \(.clip).npz"' "$record/quality.json" | sha256sum -c -)
mkdir "$run"
export WANDB_DIR="$run"
cp "$record/git_commit.txt" "$run/parent_commit.txt"
{
    echo "project=$sha"
    echo "mozi_rl=$(git -C "$upstream" rev-parse HEAD)"
    echo "parent=$base"
    echo "gpu_index=$card"
    sha256sum scripts/patches/cuda-reward-indices.patch
    "$py" --version
} > "$run/git_commit.txt"
# Patch only the run's private copy of the frozen training sources.
src="$run/source"
mkdir "$src"
cp -R "$upstream/rl" "$src/"
for dir in tools model bam; do ln -s "$upstream/$dir" "$src/$dir"; done
patch -s -d "$src" -p1 < scripts/patches/cuda-reward-indices.patch
export PYTHONPATH="$src"
cd "$src"
entry=(-m rl.tasks.supermimic.train)
case ${2:-} in
    --e1)
        exec bash "$repo/scripts/train_e1.sh" "$repo" "$run" "$src" "$refs" "$py" "${3:?arm}" "${4:?seed}" ;;
    --wp4)
        horizon=${3:?policy horizon}
        [[ $horizon == 8 || $horizon == 16 ]]
        patch -s -d "$src" -p1 < "$repo/scripts/patches/wp4-snapshots.patch"
        (cd "$repo" && sha256sum scripts/patches/wp4-snapshots.patch) >> "$run/git_commit.txt"
        echo "policy_horizon=$horizon" >> "$run/git_commit.txt"
        export PYTHONPATH="$src:$repo/eval"
        "$py" -u "${entry[@]}" --recipe gencoord-moziv1 --motion "$refs" --no-cyclic \
            --resume "$runs/$base/train" --run-dir "$run/train" --seed 42 --num-envs 512 --iterations 3072 \
            --wm-batch-size 512 --wm-num-batches 4 --policy-batch-size 512 --replay-ratio 12 \
            --policy-horizon "$horizon" --buffer-size 256 --log-interval 64 --save-interval 1024 \
            --min-free-vram-gb 0 > "$run/train.log" 2>&1
        for step in 1024 2048 3072; do
            (cd "$run/train/checkpoints/iter$step" && sha256sum -c sha256.txt)
        done
        exit 0 ;;
    --wp2-tune)
        [[ $3 =~ ^wp2-[a-zA-Z0-9._-]+$ && $4 =~ ^[0-9]{3,4}$ ]]
        exec bash "$repo/scripts/train_wp2.sh" "$repo" "$run" "$src" "$runs/$base/train" "$refs" "$py" "$runs/$3" "$4" ;;
    --wp2)
        exec bash "$repo/scripts/train_wp2.sh" "$repo" "$run" "$src" "$runs/$base/train" "$refs" "$py" ;;
    --stage3|--stage3-velocity)
        extra=()
        if [[ $2 == --stage3-velocity ]]; then
            [[ $3 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
            extra=("$runs/$3/warm")
        fi
        exec bash "$repo/scripts/train_stage3.sh" "$repo" "$run" "$src" "$runs/$base/train" \
            "$refs" "$runs/stage1b-f0c1250/train/checkpoints/policy_iter2048.onnx" "$py" "${extra[@]}" ;;
    --recover-origin) entry=("$repo/eval/stage3_origin.py" capture) ;;
    "") ;;
    *) echo 'Unknown training mode' >&2; exit 2 ;;
esac
"$py" -u "${entry[@]}" --recipe gencoord-moziv1 --motion "$refs" --no-cyclic \
    --resume "$runs/$base/train" --run-dir "$run/train" --seed 42 --num-envs 512 --iterations 4096 \
    --wm-batch-size 512 --wm-num-batches 4 --policy-batch-size 512 --replay-ratio 12 \
    --buffer-size 256 --log-interval 64 --save-interval 1024 --min-free-vram-gb 0 > "$run/train.log" 2>&1
(cd "$run/train" && sha256sum actor.pt world_model.pt critic.pt policy.onnx > "$run/checkpoints.sha256")
if [[ ${2:-} == --recover-origin ]]; then
    snapshot=train/checkpoints/policy_iter2048.onnx
    exec "$py" "$repo/eval/stage3_origin.py" compare "$runs/stage1b-f0c1250/$snapshot" \
        "$run/$snapshot" "$run/origin_comparison.json"
fi
"$py" "$repo/eval/evaluate_stage1b.py" "$run" "$repo/configs/stage1.json" "$refs" "$run/evaluation" > "$run/eval.log"
(cd "$run" && sha256sum train/checkpoints/policy_iter*.onnx > evaluation/snapshot_weights.sha256)
