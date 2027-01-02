#!/usr/bin/env bash
# One foreground invocation per endpoint from the isolated checkout.
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -u
cd "$(dirname "$0")/.."
key=$1
[[ -z $(git status --porcelain) ]]
[[ $key =~ ^((combo|smooth|gain|rate)_(rev-)?sm|train_(slip|dual)-sm)-(42|123|456)$ ]]
p=${LAB_OUT_ROOT:?}/xbotics-supermimic/sci-bench/s6/eval-$key
[[ ! -e $p && ! -e $p.log && ! -e $p.git_commit.txt && ! -e $p.rc ]]
set -C
git rev-parse HEAD > "$p.git_commit.txt"
trap 'echo $? > "$p.rc"' EXIT
{
  time bash science/s6_cpu.sh science/s6_eval.py "$key"
  time bash science/s6_cpu.sh science/s6_eval.py "$key" --verify
} > "$p.log" 2>&1
