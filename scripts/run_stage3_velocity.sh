#!/usr/bin/env bash
# The second bounded objective starts from the same verified warm-up.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
tag=$1
[[ $tag =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
pkg=xbotics-supermimic
runs="$LAB_OUT_ROOT/$pkg"
ven="$LAB_ENV_ROOT/$pkg"
py="$ven/baseline/bin/python"
bash "$repo/scripts/run_stage1b.sh" "$tag-velocity" --stage3-velocity "$tag"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=""
export TMPDIR="$ven/tmp" XDG_CACHE_HOME="$ven/cache" TORCH_HOME="$ven/cache/torch"
export PYTHONPATH="$runs/$tag-velocity/source:$repo/eval"
"$py" "$repo/eval/verify_stage3_exports.py" "$runs/stage1b-f0c1250/train/checkpoints/policy_iter2048.onnx" \
    "$runs/$tag" "$runs/$tag-velocity"
dest="$tag-eval-velocity"
bash "$repo/scripts/run_stage2.sh" "$dest" "$runs/$tag-velocity/tune/checkpoints/iter0256"
"$py" "$repo/eval/summarize_stage3_baseline.py" "$runs/$dest" > "$runs/$dest/diagnostics.json"
"$py" "$repo/eval/compare_stage3.py" "$repo/eval/records" "$runs/$tag" "$runs/$dest"
