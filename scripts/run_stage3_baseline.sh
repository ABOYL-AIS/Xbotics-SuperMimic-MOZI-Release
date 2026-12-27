#!/usr/bin/env bash
# Re-evaluate the accepted policy and verify the instrumented endpoints against PR 11.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --short HEAD)
tag=${1:-stage3-baseline-$rev-$(date -u +%Y%m%dT%H%M%SZ)}
bash "$repo/scripts/run_stage2.sh" "$tag"
out="$LAB_OUT_ROOT/xbotics-supermimic/$tag"
py="$LAB_ENV_ROOT/xbotics-supermimic/baseline/bin/python"
PYTHONDONTWRITEBYTECODE=1 "$py" "$repo/eval/summarize_stage3_baseline.py" \
    "$out" "$repo/eval/records/stage2-2bc2d70" > "$out/diagnostics.json"
