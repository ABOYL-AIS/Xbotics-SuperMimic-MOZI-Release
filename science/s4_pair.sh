#!/usr/bin/env bash
# One foreground invocation per endpoint from the isolated checkout.
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -u
cd "$(dirname "$0")/.."
key=$1
[[ $key =~ ^[a-z0-9-]+$ ]]
p=${LAB_OUT_ROOT:?}/xbotics-supermimic/sci-bench/s4/eval-$key
[[ ! -e $p && ! -e $p.log && ! -e $p.git_commit.txt && ! -e $p.rc ]]
set -C
git rev-parse HEAD > "$p.git_commit.txt"
trap 'echo $? > "$p.rc"' EXIT
{
  time bash science/cpu.sh science/s4_eval.py "$key"
  time bash science/cpu.sh science/s4_eval.py "$key" --verify
} > "$p.log" 2>&1
