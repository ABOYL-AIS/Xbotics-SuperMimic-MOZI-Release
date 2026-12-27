#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
tag=$1
[[ $tag =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
runs="$LAB_OUT_ROOT/xbotics-supermimic"
py="$LAB_ENV_ROOT/xbotics-supermimic/baseline/bin/python"
export PYTHONDONTWRITEBYTECODE=1
for step in 0256 0512; do
    dest="$tag-eval-$step"
    bash "$repo/scripts/run_stage2.sh" "$dest" "$runs/$tag/tune/checkpoints/iter$step"
    "$py" "$repo/eval/summarize_stage3_baseline.py" "$runs/$dest" > "$runs/$dest/diagnostics.json"
done
"$py" "$repo/eval/compare_stage3.py" "$repo/eval/records" "$runs/$tag"
