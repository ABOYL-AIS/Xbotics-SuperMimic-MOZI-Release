#!/usr/bin/env bash
# Single seed, single submission. Never remove the attempt marker.
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -uC
cd "$(dirname "$0")/.."
d="$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7"
export HOME="$d/home" TMPDIR="$d/tmp" TMP="$d/tmp" TEMP="$d/tmp" MPLCONFIGDIR="$d/tmp/mpl"
[[ $# == 0 && $(stat -f -c %T "$d") == nfs* && -z $(git status --porcelain) ]]
rev=$(git rev-parse HEAD)
entry=science/s7_b2_eval.py
bash science/s7_cpu.sh "$entry" preflight
mkdir "$d/eval-b2.once"
p="$d/eval-b2-42"
echo "$rev" > "$p.git_commit.txt"
trap 'echo $? > "$p.rc"' EXIT
{
    time bash science/s7_cpu.sh "$entry" evaluate
    time bash science/s7_cpu.sh "$entry" verify
} > "$p.log" 2>&1
