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
tag=${1:-wp1-${rev:0:7}-$(date -u +%Y%m%dT%H%M%SZ)}
[[ $tag =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
out="$runs/$tag"
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
df -h / "$runs"
for d in "$repo" "$runs" "$ven" "$data" "$deps"; do [[ $(findmnt -T "$d" -no FSTYPE) == nfs* ]]; done
export UV_CACHE_DIR="$ven/cache/uv" PIP_CACHE_DIR="$ven/cache/pip" HF_HOME="$ven/cache/hf" TORCH_HOME="$ven/cache/torch" TMPDIR="$ven/tmp"
export XDG_CACHE_HOME="$ven/cache" XDG_CONFIG_HOME="$ven/config" XDG_STATE_HOME="$ven/state" XDG_DATA_HOME="$ven/data"
export CUDA_CACHE_PATH="$ven/cache/cuda" __GL_SHADER_DISK_CACHE_PATH="$ven/cache/egl" MPLCONFIGDIR="$ven/cache/mpl"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
py="$ven/baseline/bin/python"
mozi="$deps/mozi-stage1"
motrix="$deps/MotrixLab-stage0"
for d in "$repo" "$mozi" "$motrix"; do [[ -z $(git -C "$d" status --porcelain) ]]; done
[[ $(git -C "$mozi" rev-parse HEAD) == db66e771ed8fef0f0d43f0baf0d59b09a45539a8 ]]
[[ $(git -C "$motrix" rev-parse HEAD) == d72338a0da1c877b754a4688b49d59917bd8a731 ]]
export PYTHONPATH="$repo/eval:$mozi:$motrix/motrix_env_core/src:$motrix/motrix_env_motrixsim/src"
export MTX_SITE="$ven/stage0/lib/python3.12/site-packages"
policy="$runs/stage1b-f0c1250/train/checkpoints/policy_iter2048.onnx"
config="$repo/configs/wp1.json"
v="$ven/wp1-video"
uv="$ven/uv-tool/bin/uv"
mkdir "$out"
cd "$out"
{
    echo "project=$rev"
    echo "merged_main=13e13936c1cbd20c56ac87f4863b86371d721a3f"
    echo "mozi_rl=$(git -C "$mozi" rev-parse HEAD)"
    echo "MotrixLab=$(git -C "$motrix" rev-parse HEAD)"
    "$py" --version
} > git_commit.txt
if [[ ! -d "$v" ]]; then
    "$uv" venv --python "$ven/bin/python3.12" "$v"
    "$uv" pip install --python "$v/bin/python" --index-url https://pypi.org/simple -r "$repo/configs/wp1-video.lock"
fi
"$uv" pip freeze --python "$v/bin/python" > video.lock
diff -u "$repo/configs/wp1-video.lock" video.lock
echo "38b3fe2a3b79d6835bead11407aa747df81925229a9db48e21559b5a885fa9ca  $policy" | sha256sum --check --status
env -u PYTHONPATH "$v/bin/python" "$repo/scripts/wp1_pose.py" "$config" "$data/wp1-video" "$out/pose"
"$py" "$repo/scripts/wp1_retarget.py" "$config" "$out/pose" "$out/refs"
CUDA_VISIBLE_DEVICES="" "$py" "$repo/eval/stage1_tracking.py" "$config" "$policy" "$out/refs" "$out/mj_oracle" > oracle.log
scene=$(mktemp -d "$TMPDIR/wp1-scene.XXXXXX")
CUDA_VISIBLE_DEVICES="" "$py" -c 'import os, runpy, sys; sys.path.append(os.environ["MTX_SITE"]); runpy.run_module("wp1_pair",run_name="__main__")' \
    "$repo" "$policy" "$out/refs" "$out" "$scene"
"$py" "$repo/eval/stage4_summary.py" "$out"
"$py" "$repo/eval/render_wp1.py" "$out"
env -u PYTHONPATH "$v/bin/python" "$repo/scripts/wp1_check.py" "$out"
