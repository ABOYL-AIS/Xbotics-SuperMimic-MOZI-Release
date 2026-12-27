#!/usr/bin/env bash
# CPU-only evaluation in the existing Stage-0 and Stage-1b NFS environment.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse HEAD)
pkg=xbotics-supermimic
ven="$LAB_ENV_ROOT/$pkg"
deps="$LAB_REPO_ROOT/$pkg-upstream"
runs="$LAB_OUT_ROOT/$pkg"
refs="$LAB_DATA_ROOT/$pkg/stage1-fdc2717"
tag=${1:-stage2-${rev:0:7}-$(date -u +%Y%m%dT%H%M%SZ)}
[[ $tag =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
out="$runs/$tag"
for dir in "$runs" "$refs" "$ven" "$deps"; do [[ $(findmnt -T "$dir" -no FSTYPE) == nfs* ]]; done
export UV_CACHE_DIR="$ven/cache/uv" PIP_CACHE_DIR="$ven/cache/pip" TORCH_HOME="$ven/cache/torch" HF_HOME="$ven/cache/hf" TMPDIR="$ven/tmp"
export XDG_CACHE_HOME="$ven/cache" XDG_CONFIG_HOME="$ven/config" XDG_STATE_HOME="$ven/state" XDG_DATA_HOME="$ven/data"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
nvidia-smi --query-gpu=index,memory.free --format=csv
df -h / "$runs"
mozi="$deps/mozi-stage1"
motrix="$deps/MotrixLab-stage0"
for dir in "$repo" "$mozi" "$motrix"; do [[ -z $(git -C "$dir" status --porcelain) ]]; done
[[ $(git -C "$mozi" rev-parse HEAD) == db66e771ed8fef0f0d43f0baf0d59b09a45539a8 ]]
[[ $(git -C "$motrix" rev-parse HEAD) == d72338a0da1c877b754a4688b49d59917bd8a731 ]]
py="$ven/baseline/bin/python"
export PYTHONPATH="$repo/eval:$mozi:$motrix/motrix_env_core/src:$motrix/motrix_env_motrixsim/src"
export MTX_SITE="$ven/stage0/lib/python3.12/site-packages"
policy="$runs/stage1b-f0c1250/train/checkpoints/policy_iter2048.onnx"
mkdir "$out"
scene=$(mktemp -d "$TMPDIR/stage2-scene.XXXXXX")
cd "$out"
{
    echo "project=$rev"
    echo "mozi_rl=$(git -C "$mozi" rev-parse HEAD)"
    echo "MotrixLab=$(git -C "$motrix" rev-parse HEAD)"
    "$py" --version
} > git_commit.txt
oracle="$runs/stage1b-f0c1250/evaluation/2048/frames.csv.gz"
extra=()
if [[ -n ${2:-} ]]; then
    snap=$2
    [[ $(realpath "$snap") == "$runs"/*/tune/checkpoints/iter* ]]
    (cd "$snap" && sha256sum -c sha256.txt)
    policy="$snap/policy.onnx"
    "$py" "$repo/eval/stage1_tracking.py" "$repo/configs/stage1.json" "$policy" "$refs" "$out/mj_oracle" > oracle.log
    oracle="$out/mj_oracle/frames.csv.gz"
    extra=(--policy-sha256 "$(awk '$2 == "policy.onnx" {print $1}' "$snap/sha256.txt")"
           --tracking-report "$out/mj_oracle/tracking.json")
fi
# Append the Stage-0 site after the baseline environment. MuJoCo, NumPy and ORT
# resolve to the exact B versions, while the MotrixSim extension comes from A.
"$py" -c 'import os, sys, runpy; sys.path.append(os.environ["MTX_SITE"]); runpy.run_module("stage2_pair",run_name="__main__")' \
    "$repo/configs/stage1.json" "$policy" "$refs" "$repo/eval/records" "$out" "$scene" \
    "$oracle" "${extra[@]}"
