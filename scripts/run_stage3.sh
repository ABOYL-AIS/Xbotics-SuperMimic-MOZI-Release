#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --short HEAD)
tag=${1:-stage3-$rev-$(date -u +%Y%m%dT%H%M%SZ)}
df -h / .
bash "$repo/scripts/run_stage3_baseline.sh" "$tag-baseline"
bash "$repo/scripts/run_stage1b.sh" "$tag" --stage3
bash "$repo/scripts/evaluate_stage3.sh" "$tag"
bash "$repo/scripts/run_stage3_velocity.sh" "$tag"
